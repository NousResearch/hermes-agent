"""A plugin's MCP server that no built-in watcher knows gets a watcher Hermes writes, end to end.

A tiny real Agent Plugins v1 package declares an issue-tracker stdio server (``list_issues``,
``get_issue`` read-only; ``create_issue`` not). Watching it from a script (no terminal) is refused with
the way to set it up, saving nothing. The watch-setup turn, driven by a scripted model through the real
tool dispatch against the real MCP handshake, lists only the read tools, has a spec naming
``create_issue`` refused, proposes one that reads, and ends in an approval card; once approved the
watcher's ticks baseline the tracker and queue only what changes later, and the write tool is never
reached. Every step runs in a real subprocess against a temp ``HERMES_HOME``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from tests.e2e.core.mcp_plugins._helpers import E2EHome, build_home
from tests.e2e.core.mcp_plugins._plugin_helpers import MCP_SCHEMA, PLUGIN_SCHEMA, reap_tagged
from tests.e2e.core.parity._helpers import hermes_argv

pytestmark = [
    pytest.mark.platforms("linux"),  # process-tree cleanup uses /proc
    pytest.mark.live_system_guard_bypass,  # teardown SIGKILLs only processes carrying this test's tag
]

SERVER = Path(__file__).with_name("fake_issues_server.py")


def _stamp(minutes_ago: float) -> str:
    return (datetime.now(UTC) - timedelta(minutes=minutes_ago)).isoformat(timespec="seconds")


def _issues_plugin(eh: E2EHome) -> Path:
    root = eh.hermes_home / "plugins" / "issueplug"
    root.mkdir(parents=True)
    (root / "plugin.json").write_text(json.dumps({"$schema": PLUGIN_SCHEMA, "name": "issueplug", "version": "1.0.0"}),
                                      encoding="utf-8")
    box = eh.root / "issues.json"
    server = {"type": "stdio", "command": "./run-issues", "env": {"FAKEISSUES_BOX": str(box), "PARITY_TREE_TAG": eh.tag}}
    (root / "mcp.json").write_text(json.dumps({"$schema": MCP_SCHEMA, "mcpServers": {"issues": server}}), encoding="utf-8")
    launcher = root / "run-issues"
    launcher.write_text(f"#!/bin/sh\nexec '{sys.executable}' '{SERVER}' \"$@\"\n", encoding="utf-8")
    launcher.chmod(0o755)
    box.write_text(json.dumps({"issues": [
        {"id": "ISS-1", "title": "Old login bug", "body": "seen last week", "author": "Dana", "state": "open",
         "updated": _stamp(7 * 24 * 60)},
        {"id": "ISS-2", "title": "Checkout fails on Safari", "body": "Customers cannot pay since 9am.",
         "author": "Sam", "state": "open", "updated": _stamp(20)}]}), encoding="utf-8")
    return box


_SPEC = {"what": "issues assigned to you", "kind": "issue",
         "list": {"tool": "list_issues", "args": {"updated_after": "{since}", "limit": 50}},
         "items": "result.issues.*",
         "fields": {"id": "key", "time": "updated_at", "title": "summary", "from": "reporter.display",
                    "excerpt": "body", "status": "state", "url": "link"}}

_SETUP = """
import json, sys
import tools.connectors.tool  # registers the watch-setup tools
from awareness.consent import WatchAccount
from awareness.watch_setup import setup_from_chat
from tools.calls import handle_function_call

spec = json.loads(sys.argv[1])
steps = [("watch_setup_tools", {}), ("watch_setup_read", {"tool": "list_issues", "arguments": {}}),
         ("watch_setup_propose", {"spec": {**spec, "list": {"tool": "create_issue", "args": {"title": "x"}}}}),
         ("watch_setup_propose", {"spec": spec})]
seen = []

def run(prompt, session_id):
    for name, args in steps:
        seen.append(handle_function_call(name, args, session_id=session_id, task_id=session_id,
                                         enabled_toolsets=["awareness_authoring"]))
    return {"final_response": "I will watch your issues."}

cards = []
result = setup_from_chat(WatchAccount.parse("mcp:issues"), lambda card: cards.append(card.message) or True, run_turn=run)
print(json.dumps({"result": result, "card": cards[0] if cards else "", "seen": seen}))
"""

_TICK = """
import json
from awareness.consent import WatchAccount
from awareness import pull, queue
tick = pull.run_watch_tick(WatchAccount.parse("mcp:issues"))
print(json.dumps({"seen": tick.seen, "queue": [[c.kind, c.item_id.split(":")[0], c.title, c.summary.get("body_excerpt")]
                                                for c in queue.list_changes(None, limit=20)]}))
"""


def _py(eh: E2EHome, code: str, *args: str) -> dict:
    proc = subprocess.run([sys.executable, "-c", code, *args], env=eh.env(), cwd=eh.project, capture_output=True,
                          text=True, timeout=180, check=False, encoding="utf-8")
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_hermes_writes_a_read_only_watcher_for_an_unknown_plugin_server(tmp_path: Path) -> None:
    eh = build_home(tmp_path, "http://127.0.0.1:9/v1", extra={"plugins": {"enabled": ["issueplug"]}})
    box = _issues_plugin(eh)
    try:
        on = subprocess.run(hermes_argv("connectors", "watch", "mcp:issues", "on"), env=eh.env(), cwd=eh.project,
                            capture_output=True, text=True, timeout=180, check=False, stdin=subprocess.DEVNULL)
        assert on.returncode == 2 and "no ready-made watcher" in on.stderr, (on.stdout, on.stderr[-1500:])

        setup = _py(eh, _SETUP, json.dumps(_SPEC))
        assert setup["result"]["status"] == "watching", setup
        listed, _read, refused, proposed = setup["seen"]
        assert "list_issues" in listed and "get_issue" in listed and "create_issue" not in listed
        assert "not marked read-only" in refused
        assert '"found": 2' in proposed
        assert setup["card"].startswith("Hermes will check the issues server for issues assigned to you every "
                                        "5 minutes. It can only read"), setup["card"]
        assert "Checkout fails on Safari" in setup["card"]

        first = _py(eh, _TICK)  # the baseline: only the last two hours of what exists are new
        assert first["queue"] == [["issue", "ISS-2", "Checkout fails on Safari", "Customers cannot pay since 9am."]]
        data = json.loads(box.read_text(encoding="utf-8"))
        data["issues"].append({"id": "ISS-3", "title": "Refunds stuck", "body": "Finance needs this today.",
                               "author": "Lee", "state": "open", "updated": _stamp(-1)})
        box.write_text(json.dumps(data), encoding="utf-8")
        second = _py(eh, _TICK)
        assert sorted(row[1] for row in second["queue"]) == ["ISS-2", "ISS-3"], second

        calls = [json.loads(line) for line in box.with_suffix(".calls").read_text(encoding="utf-8").splitlines()]
        assert "create_issue" not in {c["tool"] for c in calls}
        assert calls[-1] == {"tool": "list_issues", "args": {"updated_after": calls[-1]["args"]["updated_after"],
                                                            "limit": 50}} and calls[-1]["args"]["updated_after"]
    finally:
        reap_tagged(eh)
