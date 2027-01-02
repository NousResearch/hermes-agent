"""A failed test of a local (stdio) MCP server quotes what that server printed, and nothing else.

A server that hangs or exits before the handshake leaves only "timed out" or "Connection closed". Every
surface (``hermes mcp test``, Desktop, the dashboard) shows the probe's exception text, so the output rides there.
"""

import socket
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from hermes_cli.mcp_config import _probe_single_server

SECRET = "opaque5e4d3c2b1a09f8e7"
BROKEN = """import sys, time
for _ in range(40):
    print("%(name)s cannot find module express", file=sys.stderr, flush=True)
    time.sleep(0.01)
print("Authorization: Bearer %(secret)s", file=sys.stderr, flush=True)
%(end)s
"""


def _failure(tmp_path, name: str, script: str, *args: str, **env: str) -> str:
    server = tmp_path / f"{name}.py"
    server.write_text(script, encoding="utf-8")
    with pytest.raises(Exception) as caught:
        _probe_single_server(name, {"command": sys.executable, "args": [str(server), *args], "env": env}, connect_timeout=8)
    return str(caught.value)


def test_servers_failing_side_by_side_each_quote_only_their_own_masked_output(hermes_home, tmp_path):
    scripts = {"crash": BROKEN % {"name": "crash", "secret": SECRET, "end": "sys.exit(1)"},
               "hang": BROKEN % {"name": "hang", "secret": SECRET, "end": "time.sleep(60)"}}
    with ThreadPoolExecutor() as pool:
        runs = {name: pool.submit(_failure, tmp_path, name, script) for name, script in scripts.items()}
        messages = {name: run.result() for name, run in runs.items()}
    for name, other in (("crash", "hang"), ("hang", "crash")):
        reason, _, output = messages[name].partition("\nThe server wrote:\n")
        # The last 8 lines. A server that exits is started again until the time is up, which can cut its output anywhere.
        assert reason and output.count(f"  {name} cannot find module express") in (7, 8), messages
        assert f"{other} cannot" not in output and "starting MCP server" not in output and SECRET not in messages[name]
    assert messages["hang"].endswith("  Authorization: Bearer ***")
    reason = messages["hang"].partition("\nThe server wrote:\n")[0]
    assert "'hang' timed out" in reason and "connect_timeout" in reason and "oauth" not in reason.lower()


def test_a_remote_timeout_names_the_sign_in_limit_too(hermes_home):
    with socket.create_server(("127.0.0.1", 0)) as silent:  # accepts, never answers
        url = f"http://127.0.0.1:{silent.getsockname()[1]}/mcp"
        with pytest.raises(TimeoutError) as caught:
            _probe_single_server("remote", {"url": url}, connect_timeout=2)
    reason = str(caught.value)
    assert "'remote' timed out" in reason and "connect_timeout" in reason and "oauth.timeout" in reason


def test_a_server_that_printed_nothing_keeps_the_plain_error(hermes_home, tmp_path):
    assert "The server wrote" not in _failure(tmp_path, "silent", "import sys\nsys.exit(1)\n")


def test_the_servers_configured_secrets_are_masked_and_its_plain_settings_are_not(hermes_home, tmp_path, monkeypatch):
    monkeypatch.setenv("SHOP_LOGIN", "r5t8y2u6i9o3")
    secrets = {"SHOP_KEY": "qz7mX9pL2vK8", "DB_PASSWORD": 'pa"s\\w7', "FROM_REF": "${SHOP_LOGIN}", "MYSQL_PWD": "hunter"}
    output = _failure(tmp_path, "dump", "import json, os, sys\nprint(sys.argv[1:], json.dumps({k: os.environ[k] for k in (\"SHOP_KEY\", \"DB_PASSWORD\", \"FROM_REF\", \"MYSQL_PWD\", \"STAGE\")}), file=sys.stderr)\nsys.exit(1)\n",
                      "--token", "abc987xyz21", "--api-key=k3k3k3k3", "--mode", "production", STAGE="staging-2", **secrets)
    for secret in ("qz7mX9pL2vK8", "w7", "r5t8y2u6i9o3", "abc987xyz21", "k3k3k3k3", "hunter"):
        assert secret not in output.partition("wrote:")[2], output
    assert "'--mode', 'production'" in output and '"STAGE": "staging-2"' in output
