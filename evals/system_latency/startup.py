"""Measure CLI startup with identical temporary, offline profiles."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


WORKER = """
import atexit,json,sys,time,resource
from pathlib import Path
def deny_network(event, args):
    if event == 'socket.connect':
        raise OSError("offline CLI benchmark")
sys.addaudithook(deny_network)
sys.argv[0] = "hermes"
def report():
    data=dict(cpu_ms=time.process_time()*1000,
              rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024 if sys.platform=="darwin" else 1),
              modules=len(sys.modules),
              loaded=[s for s in ("hermes_cli.update_cmd","hermes_cli.backup","persistence_assembly") if s in sys.modules])
    Path("stats.json").write_text(json.dumps(data))
atexit.register(report)
from hermes_cli.main import main
sys.exit(main())
"""


def run(root, args):
    with tempfile.TemporaryDirectory() as temp:
        profile = Path(temp) / "profile"
        profile.mkdir()
        env = dict(
            HOME=temp,
            HERMES_HOME=str(profile),
            PATH=os.environ["PATH"],
            HERMES_RUNTIME_DIR=temp + "/runtime",
            HERMES_DISABLE_LAZY_INSTALLS="1",
            UV_OFFLINE="1",
            PYTHONPATH=str(root),
            PYTHONHASHSEED="0",
            LANG="en_US.UTF-8",
            TERM="dumb",
            NO_COLOR="1",
            COLUMNS="100",
        )
        result = {}
        for phase in ("new", "repeat"):
            start = time.monotonic_ns()
            child = subprocess.run(
                [sys.executable, "-c", WORKER, *args],
                cwd=temp,
                env=env,
                capture_output=True,
                check=True,
                timeout=40,
            )
            elapsed = (time.monotonic_ns() - start) / 1e6
            assert child.stdout and not child.stderr, child.stderr[:300]
            output = child.stdout.replace(temp.encode(), b"HOME").replace(str(root).encode(), b"ROOT")
            result[phase] = dict(
                ms=elapsed,
                digest=hashlib.sha256(output).hexdigest(),
                **json.loads((Path(temp) / "stats.json").read_text()),
            )
        return result


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--pairs", type=int, default=7)
    parser.add_argument("--case", choices=("help", "plugins"), default="help")
    args = parser.parse_args()
    command = ["--help"] if args.case == "help" else ["plugins", "list"]
    roots = [p.resolve() for p in args.roots]
    expected = None
    for i in range(-1, args.pairs):
        for root in roots if i % 2 == 0 else roots[::-1]:
            assert (root / "hermes_cli/main.py").is_file()
            r = run(root, command)
            expected = expected or r["new"]["digest"]
            assert r["new"]["digest"] == r["repeat"]["digest"] == expected
            if i >= 0:
                print(json.dumps(dict(pair=i, repo=root.name, **r)), flush=True)


if __name__ == "__main__":
    main()
