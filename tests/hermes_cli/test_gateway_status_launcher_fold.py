from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli._launchers import ENTRY_POINTS, _launcher_script
from hermes_cli.gateway_status_notes import print_scrubbed_output


def _systemd_quote(arg: str) -> str:
    """systemd 249+ ``quote_command_line``: double-quote, backslash-escape, control chars as C escapes."""
    escaped = "".join("\\" + c if c in '"\\`$' else c for c in arg).replace("\n", "\\n")
    return f'"{escaped}"'


@pytest.mark.parametrize("name", ENTRY_POINTS)
@pytest.mark.parametrize("quoted", [True, False], ids=["systemd-249+", "systemd-248-"])
def test_cgroup_line_folds_the_real_launcher(capsys, tmp_path: Path, name: str, quoted: bool):
    script = _launcher_script(name, tmp_path, None)
    argv = _systemd_quote(script) if quoted else script
    out = ("     CGroup: /user.slice/hermes-gateway.service\n"
           f"             ├─824 /opt/python3 -I -c {argv} gateway run\n"
           "             └─900 node /opt/mcp/server.js --port 3000\n\nlog line\n")
    print_scrubbed_output(SimpleNamespace(stdout=out, stderr=""))
    printed = capsys.readouterr().out
    assert "├─824 /opt/python3 -I -c <hermes launcher> gateway run\n" in printed
    assert "└─900 node /opt/mcp/server.js --port 3000\n" in printed
    assert "_hermes_closure_repair" not in printed and "log line" in printed
