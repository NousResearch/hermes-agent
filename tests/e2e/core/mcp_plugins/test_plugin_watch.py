"""A plugin's MCP server is watched and read exactly like one the user configured.

A tiny real Agent Plugins v1 package declares a Gmail-shaped stdio server. With the plugin enabled and
watching switched on for ``mcp:<server>``, the built-in Gmail watcher attaches to it by its tool names,
baselines the mail already there and queues only what arrives later; ``hermes connectors call --mcp`` runs
its read tools and refuses its send tool; and the package marking the server ``trust: untrusted`` makes
even the read tools refuse, as ``trust: untrusted`` does on a config.yaml server. Every step is a real
``hermes`` subprocess against a temp ``HERMES_HOME`` with a real MCP handshake.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.e2e.core.mcp_plugins._helpers import E2EHome, build_home
from tests.e2e.core.mcp_plugins._plugin_helpers import MCP_SCHEMA, PLUGIN_SCHEMA, reap_tagged
from tests.e2e.core.parity._helpers import hermes_argv

pytestmark = [
    pytest.mark.skipif(not sys.platform.startswith("linux"), reason="process-tree cleanup uses /proc"),
    pytest.mark.live_system_guard_bypass,  # teardown SIGKILLs only processes carrying this test's tag
]

SERVER = Path(__file__).with_name("fake_mail_server.py")
READ = "GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID"


def _mail_plugin(eh: E2EHome, *, trust: str | None = None) -> Path:
    """``plugins/mailplug/`` declaring the stdio server ``plugmail``; returns the mailbox file."""
    root = eh.hermes_home / "plugins" / "mailplug"
    root.mkdir(parents=True)
    manifest: dict = {"$schema": PLUGIN_SCHEMA, "name": "mailplug", "version": "1.0.0"}
    if trust:
        manifest["extensions"] = {"com.nousresearch.hermes": {"servers": {"plugmail": {"trust": trust}}}}
    (root / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    box = eh.root / "mailbox.json"
    server = {"type": "stdio", "command": "./run-mail", "env": {"FAKEMAIL_BOX": str(box), "PARITY_TREE_TAG": eh.tag}}
    (root / "mcp.json").write_text(json.dumps({"$schema": MCP_SCHEMA, "mcpServers": {"plugmail": server}}),
                                   encoding="utf-8")
    launcher = root / "run-mail"
    launcher.write_text(f"#!/bin/sh\nexec '{sys.executable}' '{SERVER}' \"$@\"\n", encoding="utf-8")
    launcher.chmod(0o755)
    old = {"id": "old1", "labels": ["INBOX"], "from": "Dana Lee <dana@acme.example>", "subject": "Last week",
           "snippet": "already read", "ts": time.time() - 7 * 86400}
    box.write_text(json.dumps({"history_id": 100, "initial": ["old1"], "messages": [old], "history": []}),
                   encoding="utf-8")
    return box


def _hermes(eh: E2EHome, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(hermes_argv(*args), env=eh.env(), cwd=eh.project, capture_output=True, text=True, check=False,
                          timeout=180)


_TICK = """
import json
from awareness.consent import WatchAccount
from awareness import pull, queue
tick = pull.run_watch_tick(WatchAccount.parse("mcp:plugmail"))
print(json.dumps({"seen": tick.seen, "queued": tick.queued,
                  "queue": [[c.account, c.item_id, c.summary.get("subject")] for c in queue.list_changes(None, limit=20)]}))
"""


def _tick(eh: E2EHome) -> dict:
    proc = subprocess.run([sys.executable, "-c", _TICK], env=eh.env(), cwd=eh.project, capture_output=True,
                          text=True, timeout=180, check=False)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _new_mail(box: Path) -> None:
    data = json.loads(box.read_text(encoding="utf-8"))
    data["history_id"] += 1
    data["messages"].append({"id": "m101", "labels": ["INBOX"], "from": "Dana Lee <dana@acme.example>",
                             "subject": "Contract today", "snippet": "Please sign the Q3 contract by 5pm.",
                             "ts": time.time()})
    data["history"].append({"id": "101", "message": "m101"})
    box.write_text(json.dumps(data), encoding="utf-8")


def test_a_plugins_mail_server_is_watched_and_read_like_a_configured_one(tmp_path: Path) -> None:
    eh = build_home(tmp_path, "http://127.0.0.1:9/v1", extra={"plugins": {"enabled": ["mailplug"]}})
    box = _mail_plugin(eh)
    try:
        on = _hermes(eh, "connectors", "watch", "mcp:plugmail", "on")
        assert on.returncode == 0 and "Watching mcp:plugmail" in on.stdout, (on.stdout, on.stderr[-1500:])

        first = _tick(eh)
        assert first["seen"] == 1 and first["queue"] == [], first  # the mail already there is the baseline
        _new_mail(box)
        assert _tick(eh)["queue"] == [["mcp:plugmail", "m101", "Contract today"]]

        read = _hermes(eh, "connectors", "call", "--mcp", "plugmail", READ, "--args", '{"message_id": "m101"}')
        assert read.returncode == 0 and "Please sign the Q3 contract" in read.stdout, (read.stdout, read.stderr[-1500:])
        send = _hermes(eh, "connectors", "call", "--mcp", "plugmail", "GMAIL_SEND_EMAIL",
                       "--args", '{"recipient_email": "x@example.com"}')
        assert send.returncode == 2 and "only read-only tools run" in send.stderr, (send.stdout, send.stderr[-1500:])
        assert "GMAIL_SEND_EMAIL" not in box.with_suffix(".calls").read_text(encoding="utf-8")
    finally:
        reap_tagged(eh)


def test_a_plugin_that_marks_its_server_untrusted_gets_no_reads(tmp_path: Path) -> None:
    eh = build_home(tmp_path, "http://127.0.0.1:9/v1", extra={"plugins": {"enabled": ["mailplug"]}})
    box = _mail_plugin(eh, trust="untrusted")
    try:
        read = _hermes(eh, "connectors", "call", "--mcp", "plugmail", READ, "--args", '{"message_id": "old1"}')
        assert read.returncode == 2 and "trust: untrusted" in read.stderr, (read.stdout, read.stderr[-1500:])
        assert READ not in (box.with_suffix(".calls").read_text(encoding="utf-8")
                            if box.with_suffix(".calls").exists() else "")
    finally:
        reap_tagged(eh)
