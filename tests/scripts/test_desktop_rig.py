"""desktop-rig teardown and port contracts (scripts/desktop_rig)."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.desktop_rig import fake_provider, paths, procs, rig, trees
from tests.waiting import wait_until

# A run's root that starts a grandchild in a NEW session, the way an Electron leg starts its
# backend: it is outside the root's process group, so only the run tag can find it.
ROOT = """
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True)
open(sys.argv[1], "w").write(str(child.pid))
time.sleep(120)
"""


@pytest.mark.platforms("linux")
@pytest.mark.live_system_guard_bypass  # real signals to the test's own spawned tree are the contract
def test_a_run_owns_its_tree_and_slots_until_down(tmp_path: Path):
    """Another `up` naming a live run's slot refuses before its checkout touches that tree;
    `down` then stops the run's whole tree and nothing it did not start."""
    slot = paths.trees_root() / "leg-head"
    slot.parent.mkdir(parents=True)
    trees.git("worktree", "add", "--quiet", "--detach", "--no-checkout", str(slot), "HEAD")
    run = rig.Run("t0", {"run": "t0", "created": 0, "procs": [], "legs": [{"tree": str(slot)}], "machines": [], "ports": []})
    run.dir.mkdir(parents=True)
    pid_file = tmp_path / "grandchild.pid"
    root = run.spawn("root", [sys.executable, "-c", ROOT, str(pid_file)], env={"PATH": "/usr/bin:/bin"}, cwd=tmp_path)
    grandchild = int(wait_until(lambda: pid_file.exists() and pid_file.read_text(encoding="utf-8-sig"), what="grandchild pid"))
    bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True)
    try:
        trees.git("checkout", "HEAD", "--", "README.md", cwd=slot)
        (slot / "README.md").write_text("the live run's edit", encoding="utf-8")

        with pytest.raises(SystemExit, match="run t0 is live"):
            rig.up([rig.Named("head", "HEAD")], [], None)
        assert (slot / "README.md").read_text(encoding="utf-8") == "the live run's edit"
        # Refs that slug alike still get trees of their own.
        assert rig._machine_slot(rig.Named("a", "feature/foo")) != rig._machine_slot(rig.Named("b", "feature-foo"))

        result = rig.down(run)

        assert procs.start_ticks(root.pid) is None
        assert procs.start_ticks(grandchild) is None
        assert result["leftover_pids"] == []
        assert bystander.poll() is None, "down signalled a process the run never started"
    finally:
        bystander.kill()
        bystander.wait()
        trees.git("worktree", "remove", "--force", str(slot))


def test_allocated_ports_are_bindable_and_never_busy_or_taken(monkeypatch):
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    low = probe.getsockname()[1]
    probe.close()
    # Hold live listeners the way a real server does (SO_REUSEADDR, so a TIME_WAIT leftover
    # does not stop us). Only ports this test holds are busy for the whole call: a port another
    # process held while we probed can be released before allocate_ports runs, and is then
    # legitimately free.
    listeners = []
    for port in range(low, low + 12):
        sock = socket.socket()
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
            sock.listen()
            listeners.append(sock)
        except OSError:
            sock.close()
    busy = {sock.getsockname()[1] for sock in listeners}
    assert busy, "no port in the window could be held"
    taken = {low + 12, low + 14}
    # Record what the real probe answered at allocation time. Probing the chosen ports again
    # afterwards would race any other process on the runner that binds one in between.
    real_port_is_free = procs.port_is_free
    probes: dict[int, bool] = {}

    def recording_port_is_free(port: int) -> bool:
        probes[port] = real_port_is_free(port)
        return probes[port]

    monkeypatch.setattr(procs, "port_is_free", recording_port_is_free)
    try:
        chosen = procs.allocate_ports(3, taken, low=low, high=low + 30)

        assert len(set(chosen)) == 3
        assert not set(chosen) & (busy | taken)
        assert all(probes.get(port) is True for port in chosen), probes
        assert not any(probes.get(port) for port in busy), probes
    finally:
        for sock in listeners:
            sock.close()


def test_scripted_tool_calls_parse_nested_json_with_brackets_in_strings():
    """A rig-tools script is one JSON value: `]]` inside an argument or a nested array never
    cuts it short, and a script spanning lines still parses."""
    script = [["drive_preview", {"action": "type", "text": "a]]b", "path": [[1, 2], [3]]}], ["read_preview", {}]]
    compact = {"role": "user", "content": "rig-tools: " + json.dumps(script)}
    assert json.loads(fake_provider.scripted_step([compact])[0]["function"]["arguments"]) == script[0][1]

    user = {"role": "user", "content": "check it\nrig-tools: " + json.dumps(script, indent=2) + "\nrig-hold: 3"}
    first, _ = fake_provider.scripted_step([user])
    second, _ = fake_provider.scripted_step([user, {"role": "assistant"}, {"role": "tool"}])
    done, hold = fake_provider.scripted_step([user, {"role": "tool"}, {"role": "tool"}])

    assert first["function"]["name"] == "drive_preview"
    assert json.loads(first["function"]["arguments"]) == script[0][1]
    assert second["function"]["name"] == "read_preview"
    assert (done, hold) == (None, 3.0)
