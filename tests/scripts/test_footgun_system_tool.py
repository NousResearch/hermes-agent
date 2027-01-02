"""check-windows-footguns.py: the bare-system-tool rule flags every list that may start a tool, not plain data."""
import importlib.util
import sys
from pathlib import Path

import pytest

RULE = "bare Windows system tool as argv[0]"


@pytest.fixture(scope="module")
def linter():
    path = Path(__file__).resolve().parents[2] / "scripts/check-windows-footguns.py"
    spec = importlib.util.spec_from_file_location("system_tool_footguns", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("source,lines", [
    ('fields = ["cmd", "output"]', []),
    ('columns = ["where", "when"]', []),
    ('print(["powershell", "bash"])', []),
    ('subprocess.run(["cmd", "/c", "cls"], executable=system_tool("cmd"))', []),
    ('subprocess.run(["cmd", "/c", "cls"],\n               executable=system_tool("cmd"))', []),
    ('argv = ["cmd", "/c", "cls"]\nsubprocess.run(argv, executable=system_tool("cmd"))', []),
    ('def a():\n    argv = ["cmd", "x"]\n    return argv\ndef b(argv):\n    subprocess.run(argv)', []),
    ('subprocess.run(["taskkill", "/T"] + flags, executable=taskkill)', []),
    ('def names():\n    return ["cmd", "where"]\nok = shell in names()', []),
    ('for name in ["cmd", "where"]:\n    print(name)', []),
    ('x = 1\f\nfields = ["cmd", "output"]', []),
    # The spawns the rule exists for.
    ('subprocess.run(["cmd", "/c", "cls"])', [1]),
    ('subprocess.Popen(\n    ["TASKKILL.exe", "/PID", pid],\n    timeout=5)', [2]),
    ('subprocess.run(args=["whoami"])', [1]),
    ('import subprocess as sp\nsp.check_output(["sc", "query"])', [2]),
    ('from subprocess import run\nrun(["icacls", path])', [2]),
    ('bounded_probe_run(["wmic", "process"], timeout=10)', [1]),
    ('subprocess.run(["taskkill", "/T"] + (["/F"] if force else []))', [1]),
    ('argv = ["tasklist"]\nsubprocess.run(argv + ["/NH"])', [1]),
    ('def f():\n    argv = ["tasklist", "/NH"] if nt else ["pgrep", "git"]\n    return subprocess.run(argv)', [2]),
    # The tree cannot show these to be harmless.
    ('_run_text(["schtasks", "/Query"])', [1]),
    ('_probe(["powershell", "-Command", "echo ok"], 5)', [1]),
    ('_run(["wmic", "ComputerSystem"])', [1]),
    ('QUERY = ["whoami", "/USER"]\ndef f():\n    return subprocess.check_output(QUERY)', [1]),
    ('def f():\n    argv = ["tasklist"]\n    def g():\n        subprocess.run(argv)\n    g()', [2]),
    ('subprocess.run([*["tasklist", "/NH"], "/V"])', [1]),
    ('for argv in (["tasklist"], ["whoami"]):\n    subprocess.run(argv)', [1]),
    ('subprocess.run(argv or ["tasklist"])', [1]),
    ('asyncio.create_subprocess_exec(*["tasklist", "/NH"])', [1]),
    ('run = subprocess.run\nrun(["cmd", "/c", "cls"])', [2]),
    ('def go(argv):\n    subprocess.run(argv)\ngo(["icacls", path])', [3]),
    ('subprocess.run([] + ["taskkill", "/F"])', [1]),
    ('if argv := ["tasklist"]:\n    subprocess.run(argv)', [1]),
    ('cmd = ["tasklist"]\nargv = cmd\nsubprocess.run(argv)', [1]),
    ('base = ["tasklist"]\nargv = base + ["/NH"]\nsubprocess.run(argv)', [1]),
    ('win = ["tasklist"]\nsubprocess.run(win if nt else ["ps"])', [1]),
    ('argv = ["tasklist"]\nsubprocess.run(list(argv))', [1]),
    ('def f():\n    return ["tasklist"]\nsubprocess.run(f())', [2]),
    ('def f():\n    global argv\n    argv = ["tasklist"]\ndef g():\n    subprocess.run(argv)', [3]),
    ('class A:\n    argv = ["tasklist"]\n    def f(self):\n        subprocess.run(self.argv)', [2]),
    ('for tool in ["cmd", "where"]:\n    subprocess.run([tool, "/?"])', [1]),
    ('subprocess.run(pick(["cmd", "/c"]))', [1]),
    ('fields = ["cmd", "output"]\nprint "not Python 3"', [1]),
])
def test_lists_that_may_start_a_tool_are_flagged(linter, source, lines):
    rules = [rule for rule in linter.FOOTGUNS if rule.name == RULE]
    assert len(rules) == 1
    assert [n for n, _, _ in linter.scan_file(Path("input.py"), rules, text=source + "\n")] == lines
