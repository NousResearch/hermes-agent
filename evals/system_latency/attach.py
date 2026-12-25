"""Offline /api/ws attach replay. Run with the provisioned Hermes developer Python.

python attach.py /path/to/base /path/to/candidate --pairs 7 > paired.jsonl
"""

import argparse
import asyncio
from itertools import pairwise
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time


def now():
    return time.monotonic_ns() / 1e6


async def exercise(peers):
    import websockets
    from gateway.run import GatewayRunner
    from gateway.run_api import start_gateway_api, stop_gateway_api
    from gateway.session_authority import initialize_session_authority
    from hermes_cli import web_server

    runner = GatewayRunner()
    await initialize_session_authority(runner, profile_id=os.environ["HERMES_HOME"], instance_id="replay")
    api = await start_gateway_api(runner)
    origin = api.api_origin.replace("http:", "ws:") + "/api/ws?token="
    url = origin + web_server._SESSION_TOKEN
    assert "tui_gateway.ws" not in sys.modules
    times = []

    async def heartbeat():
        while True:
            times.append(now())
            await asyncio.sleep(0.005)

    async def attach(i):
        async with websockets.connect(url, max_size=16 << 20) as ws:
            opened = now()
            frame = json.loads(await asyncio.wait_for(ws.recv(), 10))
            ready = now()
            assert frame["params"]["type"] == "gateway.ready"
            state = frame["params"]["payload"]
            assert state["heartbeat"] and state["session_authority"] and state["resumed_handshake"]
            await ws.send(json.dumps(dict(jsonrpc="2.0", method="gateway.ping", id=i)))
            while True:
                reply = json.loads(await asyncio.wait_for(ws.recv(), 10))
                if reply.get("id") == i:
                    assert reply["result"] == {"ok": True}
                    break
            return opened, ready, now(), state["replay_epoch"], state["skin_etag"]

    async def batch(n):
        start = now()
        times.clear()
        times.append(start)
        answers = await asyncio.gather(*(attach(i + 1) for i in range(n)))
        times.append(now())
        assert all(a[3:] == answers[0][3:] for a in answers)
        return dict(
            peers=n,
            opened=max(a[0] for a in answers) - start,
            ready=max(a[1] for a in answers) - start,
            ping=max(a[2] for a in answers) - start,
            ready_clock=max(a[1] for a in answers),
            ticks=len(times) - 2,
            max_gap=max(b - a for a, b in pairwise(times)),
            elapsed=times[-1] - start,
        )

    timer = asyncio.create_task(heartbeat())
    try:
        await asyncio.sleep(0)
        first = await batch(peers)
        assert "tui_gateway.ws" in sys.modules
        warm = [await batch(peers) for _ in range(3)]
        return dict(cold=first, warm=warm)
    finally:
        timer.cancel()
        await stop_gateway_api(api)


def worker(peers):
    denied = []

    def guard(name, args):
        if name in ("socket.connect", "socket.getaddrinfo"):
            address = args[1] if name == "socket.connect" else args[0]
            if name == "socket.connect" and not isinstance(address, tuple):
                return
            host = address[0] if isinstance(address, tuple) else address
            if host not in ("127.0.0.1", "::1", "localhost", None):
                denied.append(host)
                raise OSError("Loopback traffic only")

    sys.addaudithook(guard)
    events = asyncio.run(exercise(peers))
    assert not denied, denied
    (Path.home() / "results.json").write_text(json.dumps(events))


def sample(root, peers, profile):
    with tempfile.TemporaryDirectory() as td:
        home = Path(td)
        (home / "profile").mkdir()
        (home / "profile" / "config.yaml").write_text("{}")
        env = dict(
            PATH=os.environ["PATH"],
            HOME=td,
            HERMES_HOME=str(home / "profile"),
            HERMES_RUNTIME_DIR=str(home / "runtime"),
            PYTHONPATH=str(root),
            PYTHONNOUSERSITE="1",
            PYTHONHASHSEED="0",
            NO_PROXY="localhost,127.0.0.1",
            HTTP_PROXY="http://127.0.0.1:1",
            HTTPS_PROXY="http://127.0.0.1:1",
            LANG="en_US.UTF-8",
            TERM="dumb",
            NO_COLOR="1",
        )
        if profile:
            env["PYTHONPROFILEIMPORTTIME"] = "1"
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", str(peers)]
        launch = now()
        p = subprocess.run(
            cmd,
            cwd=td,
            env=env,
            text=True,
            capture_output=True,
            timeout=75,
            check=False,
        )
        if p.returncode or profile:
            print(p.stderr, file=sys.stderr)
        p.check_returncode()
        row = json.loads((home / "results.json").read_text())
        row["launch_ready"] = row["cold"]["ready_clock"] - launch
        row["warm_ready"] = statistics.median(r["ready"] for r in row["warm"])
        return row


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    if sys.argv[1:2] == ["--worker"]:
        worker(int(sys.argv[2]))
    else:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("roots", type=Path, nargs="+")
        p.add_argument("--pairs", type=int, default=7)
        p.add_argument("--clients", type=int, nargs="+", default=[1, 3])
        p.add_argument("--profile", action="store_true")
        args = p.parse_args()
        roots = [path.resolve() for path in args.roots]
        for n in range(args.pairs):
            for peers in args.clients:
                for root in roots[:: (-1 if n % 2 else 1)]:
                    assert (root / "gateway/run_api.py").is_file()
                    print(
                        json.dumps(
                            dict(
                                pair=n,
                                repo=str(root),
                                **sample(root, peers, args.profile),
                            )
                        ),
                        flush=True,
                    )
