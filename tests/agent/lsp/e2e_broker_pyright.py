#!/usr/bin/env python
"""Manual end-to-end check: TWO Hermes-like processes, ONE real pyright, via the shared broker.

Not collected by pytest (``e2e_`` prefix).  Run it by hand:

    ~/.hermes/hermes-agent/venv/bin/python tests/agent/lsp/e2e_broker_pyright.py --mode both

What it proves
--------------
1. ``--mode broker``: two *separate python processes* attach to one broker over its unix socket,
   each with its own workspace root, and only ONE new ``pyright-langserver`` appears on the host
   (pgrep delta, so unrelated pre-existing pyrights from the gateways are excluded).  Both
   children must get a real hover result and real diagnostics for their own file.
2. ``--mode local``: the same two children, ``lsp.shared: false`` — two new pyright processes.
   That is the before/after RSS comparison (one shared pyright vs one per process).
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PYRIGHT_CANDIDATES = [
    Path.home() / ".hermes" / "lsp" / "bin" / "pyright-langserver",
    Path.home() / ".hermes" / "profiles" / "apollo" / "lsp" / "bin" / "pyright-langserver",
]

CHILD_SOURCE = '''\
def add(a: int, b: int) -> int:
    return a + b + "not an int"


VALUE: int = add(1, 2)
'''


def pyright_binary() -> str:
    for candidate in PYRIGHT_CANDIDATES:
        if candidate.exists():
            return str(candidate)
    found = shutil.which("pyright-langserver")
    if not found:
        raise SystemExit("no pyright-langserver found (looked in ~/.hermes/lsp/bin and PATH)")
    return found


def pyright_pids() -> set[int]:
    """Exactly the `node .../pyright-langserver --stdio` processes on the host.

    Not ``pgrep -f pyright-langserver``: the e2e children carry the binary path in their own
    argv (``--pyright /path/pyright-langserver``), so a substring scan counts clients as servers.
    """
    pids: set[int] = set()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            args = [part.decode("utf-8", "replace") for part in (entry / "cmdline").read_bytes().split(b"\0") if part]
        except OSError:
            continue
        if args and os.path.basename(args[0]) == "node" and any(
            os.path.basename(arg) == "pyright-langserver" for arg in args[1:]
        ):
            pids.add(int(entry.name))
    return pids


def pgrep_count() -> int:
    """Cross-check number: ``pgrep -c -f pyright-langserver`` (includes argv mentions)."""
    out = subprocess.run(["pgrep", "-c", "-f", "pyright-langserver"], capture_output=True, text=True, check=False)
    return int(out.stdout.strip() or 0)


def rss_mb(pid: int) -> float:
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0.0


def make_workspace(root: Path, name: str) -> Path:
    ws = root / name
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "pyrightconfig.json").write_text(
        json.dumps({"include": ["."], "typeCheckingMode": "basic", "reportMissingImports": "none"}), encoding="utf-8"
    )
    (ws / "sample.py").write_text(CHILD_SOURCE, encoding="utf-8")
    return ws


async def child(args: argparse.Namespace) -> int:
    """One Hermes-like process: attach, open its file, hover, collect diagnostics."""
    sys.path.insert(0, str(REPO))
    from agent.lsp.client import LSPClient, file_uri

    target = Path(args.file)
    client = LSPClient(
        server_id="pyright", workspace_root=args.workspace, command=[args.pyright, "--stdio"],
        cwd=args.workspace, initialization_options={"python": {"pythonPath": sys.executable}},
        shared=not args.local, shared_socket=args.socket, trusted=True,
    )
    started = time.monotonic()
    await client.start()
    version = await client.open_file(str(target), language_id="python")
    got_diagnostics = await client.wait_for_diagnostics(str(target), version, timeout=args.timeout)
    hover = await client._send_request(
        "textDocument/hover",
        {"textDocument": {"uri": file_uri(str(target))}, "position": {"line": 0, "character": 4}},
    )
    diagnostics = client.diagnostics_for(str(target))
    payload = {
        "pid": os.getpid(), "state": client.state, "private_proc": client._proc is not None,
        "attach": client.attach_info,
        "diagnostics_received": got_diagnostics, "diagnostic_count": len(diagnostics),
        "diagnostic_codes": sorted({str(d.get("code")) for d in diagnostics if isinstance(d, dict)}),
        "hover": ((hover or {}).get("contents") or {}).get("value") if isinstance(hover, dict) else None,
        "elapsed_seconds": round(time.monotonic() - started, 1),
    }
    print("CHILD_RESULT " + json.dumps(payload), flush=True)
    if args.hold:
        # Keep the session (and, in shared mode, the broker's server) alive while the parent
        # counts processes and reads RSS.  The parent terminates us.
        await asyncio.sleep(args.hold)
    await client.shutdown()
    return 0


def spawn_children(*, workspaces: list[Path], socket: str, local: bool, pyright: str, timeout: float,
                   hold: float) -> tuple[list[dict], list[subprocess.Popen]]:
    """Start one process per workspace and collect each child's CHILD_RESULT line.

    The children stay alive afterwards (``--hold``) so the caller can count language-server
    processes and read their RSS *while* the servers are serving — measuring after the clients
    exit would only ever see the broker-owned server.
    """
    procs = []
    for ws in workspaces:
        cmd = [sys.executable, __file__, "--child", "--workspace", str(ws), "--file", str(ws / "sample.py"),
               "--pyright", pyright, "--socket", socket, "--timeout", str(timeout), "--hold", str(hold)]
        if local:
            cmd.append("--local")
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO)
        procs.append(subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env))

    def read_result(proc: subprocess.Popen) -> dict:
        deadline = time.monotonic() + timeout + 120
        while time.monotonic() < deadline:
            line = proc.stdout.readline() if proc.stdout is not None else ""
            if not line:
                break
            if line.startswith("CHILD_RESULT "):
                return json.loads(line[len("CHILD_RESULT "):])
        return {"error": "child produced no result", "rc": proc.returncode}

    with ThreadPoolExecutor(max_workers=len(procs)) as pool:
        results = list(pool.map(read_result, procs))
    return results, procs


def _terminate(procs: list[subprocess.Popen], pids_to_kill: list[int]) -> None:
    for proc in procs:
        if proc.poll() is None:
            proc.terminate()
    for proc in procs:
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
    # A private (non-broker) server is the child's own session leader: killing the child leaves
    # it running.  Kill exactly the pids we measured as new — never a pre-existing gateway server.
    for pid in pids_to_kill:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(os.getpgid(pid), signal.SIGTERM)


async def wait_for_broker(sock: Path, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if sock.exists():
            try:
                _, writer = await asyncio.open_unix_connection(str(sock))
            except OSError:
                await asyncio.sleep(0.1)
                continue
            writer.close()
            return
        await asyncio.sleep(0.1)
    raise SystemExit(f"broker never came up on {sock}")


def run_mode(mode: str, *, root: Path, pyright: str, timeout: float, hold: float = 25.0) -> dict:
    workspaces = [make_workspace(root, "ws-a"), make_workspace(root, "ws-b")]
    socket = root / f"broker-{mode}.sock"
    before = pyright_pids()
    broker = None
    if mode == "broker":
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO)
        broker = subprocess.Popen(
            [sys.executable, "-m", "agent.lsp.broker", "--socket", str(socket), "--idle-timeout", "120",
             "--state-file", str(root / "broker-state.json")],
            env=env, cwd=str(REPO), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        asyncio.run(wait_for_broker(socket))
    started = time.monotonic()
    procs: list[subprocess.Popen] = []
    children: list[dict] = []
    new_pids: list[int] = []
    rss: dict[int, float] = {}
    state = None
    elapsed = 0.0
    try:
        children, procs = spawn_children(workspaces=workspaces, socket=str(socket), local=(mode == "local"),
                                         pyright=pyright, timeout=timeout, hold=hold)
        elapsed = round(time.monotonic() - started, 1)
        after = pyright_pids()
        new_pids = sorted(after - before)
        # RSS must be read while the broker (and therefore the server) is still alive.
        rss = {pid: round(rss_mb(pid), 1) for pid in new_pids}
        state = json.loads((root / "broker-state.json").read_text(encoding="utf-8")) if mode == "broker" else None
    finally:
        if broker is not None:
            broker.terminate()
            try:
                broker.wait(timeout=20)
            except subprocess.TimeoutExpired:
                broker.kill()
        _terminate(procs, new_pids if mode == "local" else [])
    return {
        "mode": mode, "new_pyright_pids": new_pids, "new_pyright_count": len(new_pids),
        "rss_mb_per_new_pyright": rss, "rss_mb_total": round(sum(rss.values()), 1),
        "children": children, "wall_seconds": elapsed, "broker_state": state,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["broker", "local", "both"], default="both")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--keep", action="store_true", help="keep the temporary workspaces")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--workspace", default="")
    parser.add_argument("--file", default="")
    parser.add_argument("--pyright", default="")
    parser.add_argument("--socket", default="")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--hold", type=float, default=0.0, help="seconds to stay alive after reporting")
    args = parser.parse_args()

    if args.child:
        return asyncio.run(child(args))

    pyright = pyright_binary()
    root = Path(tempfile.mkdtemp(prefix="lsp-broker-e2e-"))
    print(f"pyright: {pyright}\nworkdir: {root}\npyright processes before: {len(pyright_pids())} "
          f"(pgrep -c: {pgrep_count()})")
    modes = ["broker", "local"] if args.mode == "both" else [args.mode]
    reports = []
    for mode in modes:
        report = run_mode(mode, root=root, pyright=pyright, timeout=args.timeout)
        reports.append(report)
        print(f"\n=== mode={mode} ===")
        print(json.dumps(report, indent=2))
    ok = True
    for report in reports:
        expected = 1 if report["mode"] == "broker" else 2
        children_ok = all(c.get("diagnostics_received") and c.get("hover") and c.get("state") == "running"
                          for c in report["children"])
        if report["new_pyright_count"] != expected:
            print(f"FAIL {report['mode']}: {report['new_pyright_count']} new pyright processes, expected {expected}")
            ok = False
        if not children_ok:
            print(f"FAIL {report['mode']}: a child did not get diagnostics/hover: {report['children']}")
            ok = False
        if report["mode"] == "broker":
            attached = [((c.get("attach") or {}).get("server_pid")) for c in report["children"]]
            if len(set(attached)) != 1 or attached[0] is None:
                print(f"FAIL broker: children attached to different servers: {attached}")
                ok = False
            if not any((c.get("attach") or {}).get("reused") for c in report["children"]):
                print(f"FAIL broker: no child reported reusing the running server: {attached}")
                ok = False
    if args.keep:
        print(f"\nkept {root}")
    else:
        shutil.rmtree(root, ignore_errors=True)
    print("\nE2E " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
