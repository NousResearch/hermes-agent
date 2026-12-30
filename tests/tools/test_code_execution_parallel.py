"""hermes_tools.parallel(): consecutive reads in one batch run concurrently, writes and
terminal stay ordered barriers, and the cell budget counts every dispatched call."""

import json
import os
import socket
import threading
from typing import Any
from unittest.mock import MagicMock, patch

from tools.code_execution_rpc import RpcLog, _handle_rpc_batch, _rpc_server_loop
from tools.code_execution_tool import _sandbox_tools_for, generate_hermes_tools_module
from tools.code_kernel import CellAuthority

_TOKEN = "test-rpc-token"


def test_parallel_batch_runs_reads_concurrently_and_keeps_barriers_ordered():
    allowed = _sandbox_tools_for(None)
    # All three reads must be inside dispatch at once, or the barrier times out (serial = red).
    readers_together = threading.Barrier(3, timeout=10)
    order, named_in_flight, lock = [], [], threading.Lock()

    def dispatch(name, args, **_kw):
        if name != "terminal" and args.get("tag") in {"a", "b", "c"}:
            readers_together.wait()
            named_in_flight.append(log.in_flight)  # what a cell killed now would report
            readers_together.wait()
        with lock:
            order.append(args.get("tag") or args.get("command"))
        return json.dumps({"tool": name, "tag": args.get("tag") or args.get("command")})

    counter, log, stop = [0], RpcLog(), threading.Event()
    server_conn, client = socket.socketpair()
    server_sock = MagicMock(spec=socket.socket)
    server_sock.accept.return_value = (server_conn, ("peer", 0))

    def serve():
        with patch("tools.calls.handle_function_call", side_effect=dispatch):
            _rpc_server_loop(server_sock, "t", log, counter, max_tool_calls=10,
                             allowed_tools=allowed, stop_event=stop, rpc_token=_TOKEN)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    ns: dict[str, Any] = {"__name__": "hermes_tools"}
    try:
        with patch.dict(os.environ, {"HERMES_RPC_TOKEN": _TOKEN}):
            exec(generate_hermes_tools_module(list(allowed), transport="uds"), ns)
            ns["_sock"] = client
            results = ns["parallel"]([
                ("web_search", {"query": "x", "tag": "a"}),
                ("web_search", {"query": "y", "tag": "b"}),
                ("read_file", {"path": "/etc/hostname", "tag": "c"}),
                ("terminal", {"command": "echo t"}),
                ("web_search", {"query": "z", "tag": "d"}),
            ])
    finally:
        client.close()
        stop.set()
        thread.join(timeout=5)

    assert [r["tag"] for r in results] == ["a", "b", "c", "echo t", "d"]
    assert sorted(order[:3]) == ["a", "b", "c"] and order[3:] == ["echo t", "d"]
    assert counter == [5] and len(log) == 5
    assert [sorted(names.split(", ")) for names in named_in_flight] == [["read_file", "web_search", "web_search"]] * 3
    assert log.in_flight is None


def test_cell_authority_serves_concurrent_dispatches():
    """A session kernel's cell context is one contextvars.Context; two parallel() workers
    entering it at once raised 'cannot enter context' before the snapshot fallback."""
    authority = CellAuthority("t")
    inside = threading.Barrier(2, timeout=10)

    def slow(name, args, **_kw):
        inside.wait()
        return json.dumps({"ok": name})

    results, errors = [], []

    def call():
        try:
            results.append(authority.dispatch("web_search", {"query": "q"}))
        except Exception as exc:  # surfaced via the assertion below
            errors.append(repr(exc))

    with patch("tools.calls.handle_function_call", side_effect=slow):
        threads = [threading.Thread(target=call) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)

    assert errors == [] and len(results) == 2


def test_parallel_batch_starts_nothing_after_the_cell_ends():
    """A write queued behind a slow read must not start once the cell timed out."""
    stop, dispatched = threading.Event(), []

    def dispatch(name, args):
        dispatched.append(name)
        stop.set()  # the cell's timeout fires while this read is still running
        return json.dumps({"ok": name})

    out = json.loads(_handle_rpc_batch(
        [{"tool": "web_search", "args": {"query": "slow"}},
         {"tool": "write_file", "args": {"path": "x.txt", "content": "late"}}],
        allowed_tools=frozenset({"web_search", "write_file"}), tool_call_counter=[0],
        max_tool_calls=10, dispatch=dispatch, tool_call_log=[], call_start=0.0,
        where="sandbox", stop_event=stop))

    assert dispatched == ["web_search"]
    assert "cell ended" in json.loads(out[1])["error"]
