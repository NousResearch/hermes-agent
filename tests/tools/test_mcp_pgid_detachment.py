"""Regression: MCP stdio capture must not attribute a gateway-group sibling.

``_run_stdio`` identifies the new stdio child by snapshotting *all* new direct
children around ``stdio_client``. Concurrent gateway helpers spawned without
``start_new_session`` (observed: ``buzz`` CLI) share the gateway pgid and used
to land in ``_stdio_pgids`` under the MCP server's name. The shutdown sweep then
logged "pgid matches gateway pgid; skipping killpg" and per-pid-killed the
wrong process.

The SDK spawn path *does* detach (``start_new_session=True``). The defect is
capture: a shared-group pid is never the MCP server and must not be ledgered.
The killpg-vs-self guard in ``_signal_mcp_process`` stays for genuine
shared-group leftovers.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tools import mcp_tool
from tools import mcp_tool_lifecycle as _mcp_lifecycle

pytestmark = [
    pytest.mark.skipif(
        not hasattr(os, "getpgrp") or not hasattr(os, "getpgid"),
        reason="POSIX process groups required",
    ),
    pytest.mark.skipif(not mcp_tool._MCP_AVAILABLE, reason="MCP SDK not installed"),
]

_SLEEPER = [sys.executable, "-c", "import time; time.sleep(30)"]


def _clear_stdio_ledgers():
    from tools.mcp_tool import _lock
    with _lock:
        _mcp_lifecycle._stdio_pids.clear()
        _mcp_lifecycle._stdio_pgids.clear()
        _mcp_lifecycle._stdio_starttimes.clear()
        _mcp_lifecycle._orphan_stdio_pids.clear()
        _mcp_lifecycle._orphan_stdio_pid_servers.clear()


def _kill(proc):
    if proc.poll() is not None:
        return
    proc.kill()
    try:
        proc.wait(timeout=5)
    except Exception:
        pass


class TestFilterDropsGatewayGroupSiblings:
    def test_shared_pgid_sibling_is_not_kept(self):
        """A child still in our pgroup is never an MCP stdio server."""
        sibling = subprocess.Popen(_SLEEPER)
        detached = subprocess.Popen(_SLEEPER, start_new_session=True)
        try:
            assert os.getpgid(sibling.pid) == os.getpgrp()
            assert os.getpgid(detached.pid) != os.getpgrp()
            kept = _mcp_lifecycle._filter_mcp_children({sibling.pid, detached.pid})
            assert sibling.pid not in kept
            assert detached.pid in kept
        finally:
            _kill(sibling)
            _kill(detached)

    def test_only_shared_group_child_yields_empty(self):
        sibling = subprocess.Popen(_SLEEPER)
        try:
            assert _mcp_lifecycle._filter_mcp_children({sibling.pid}) == set()
        finally:
            _kill(sibling)


class TestRunStdioCapturePath:
    def test_run_stdio_does_not_attribute_gateway_group_sibling(self):
        """Full capture path: snapshot delta contains a shared-group sibling + a
        detached MCP-like child; only the detached pid is ledgered."""
        sibling = subprocess.Popen(_SLEEPER)
        detached = subprocess.Popen(_SLEEPER, start_new_session=True)
        _clear_stdio_ledgers()
        captured = {}

        async def _serve(session, timeout, **kwargs):
            captured["pids"] = dict(_mcp_lifecycle._stdio_pids)
            captured["pgids"] = dict(_mcp_lifecycle._stdio_pgids)
            return "ok"

        task = mcp_tool.MCPServerTask("robotman")
        task._serve_session = _serve
        task._session_kwargs = dict

        async def fake_preflight(name, command, args):
            return command, args

        stdio_cm = MagicMock()
        stdio_cm.__aenter__ = AsyncMock(return_value=(object(), object()))
        stdio_cm.__aexit__ = AsyncMock(return_value=False)
        session_cm = MagicMock()
        session_cm.__aenter__ = AsyncMock(return_value=MagicMock())
        session_cm.__aexit__ = AsyncMock(return_value=False)

        try:
            with open(os.devnull, "w") as errlog:
                with (
                    patch("tools.mcp_tool.stdio_client", return_value=stdio_cm),
                    patch("tools.mcp_tool.ClientSession", return_value=session_cm),
                    patch("tools.mcp_tool._preflight_stdio_command", fake_preflight),
                    patch(
                        "tools.mcp_tool_transport._connect_inputs",
                        return_value=(["echo", {}, None], set()),
                    ),
                    patch(
                        "tools.mcp_tool_lifecycle._snapshot_child_pids",
                        side_effect=[set(), {sibling.pid, detached.pid}],
                    ),
                    patch("tools.mcp_tool_lifecycle._kill_orphaned_mcp_children"),
                    patch("tools.mcp_tool_config._write_stderr_log_header"),
                    patch("tools.mcp_tool_config._get_mcp_stderr_log", return_value=errlog),
                    patch("tools.mcp_tool_transport.own_process_groups"),
                ):
                    asyncio.run(task._run_stdio({"command": "echo", "args": ["hi"]}))

            assert captured.get("pids"), "capture did not ledger any child"
            assert sibling.pid not in captured["pids"]
            assert sibling.pid not in captured["pgids"]
            assert captured["pids"].get(detached.pid) == "robotman"
            assert captured["pgids"][detached.pid] != os.getpgrp()
            # Release must not park the sibling as an MCP orphan either.
            assert sibling.pid not in _mcp_lifecycle._orphan_stdio_pids
        finally:
            _clear_stdio_ledgers()
            _kill(sibling)
            _kill(detached)


class TestSdkStdioSpawnDetaches:
    def test_sdk_stdio_client_child_has_own_pgid(self):
        """The installed SDK path hermes actually calls (anyio.open_process with
        start_new_session=True) must detach; capture-filter is not covering a
        missing setsid."""
        mcp_tool._ensure_mcp_sdk()
        params = mcp_tool.StdioServerParameters(
            command=sys.executable,
            args=["-c", "import time; time.sleep(30)"],
        )
        parent_pgid = os.getpgrp()
        before = _mcp_lifecycle._snapshot_child_pids()

        async def _spawn():
            with open(os.devnull, "w") as errlog:
                async with mcp_tool.stdio_client(params, errlog=errlog):
                    after = _mcp_lifecycle._snapshot_child_pids() - before
                    assert after, "SDK stdio_client did not leave a visible child"
                    pgids = {}
                    for pid in after:
                        try:
                            pgids[pid] = os.getpgid(pid)
                        except ProcessLookupError:
                            pgids[pid] = None
                    return after, pgids

        new_pids, pgids = asyncio.run(_spawn())
        for pid, pgid in pgids.items():
            assert pgid is not None, f"SDK stdio child pid {pid} exited before pgid capture"
            assert pgid != parent_pgid, (
                f"SDK stdio child pid {pid} stayed in the parent pgroup "
                f"{parent_pgid}; start_new_session did not take"
            )
