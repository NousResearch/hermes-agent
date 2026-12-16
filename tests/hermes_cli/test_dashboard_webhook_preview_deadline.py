"""Regex filter previews run in a worker that is killed at its deadline; simple previews stay in process.

The slow case uses a controlled stand-in worker (it sleeps and leaves a sleeping grandchild) rather
than a pathological pattern, so the deadline and tree cleanup are proven without a real slow regex.
"""

import sys
import time

import pytest

SAMPLE = {"type": "event_callback", "event": {"type": "message", "channel": "C_SAMPLE", "text": "secret-text"}}

SLOW_WORKER = """
import os, subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
with open(sys.argv[1], "w", encoding="utf-8") as f:
    f.write(f"{os.getpid()} {child.pid}")
time.sleep(60)
"""


@pytest.fixture
def client(_isolate_hermes_home):
    try:
        from starlette.testclient import TestClient
    except ImportError:
        pytest.skip("fastapi/starlette not installed")
    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN

    c = TestClient(app)
    c.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return c


def _alive(pid: int) -> bool:
    try:  # Linux-only test; a reaped-late zombie is dead for our purposes
        with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def test_regex_preview_uses_the_worker_and_simple_preview_stays_in_process(client, monkeypatch):
    import gateway.platforms.webhook_filter_preview as preview
    import hermes_cli._subprocess_compat as compat

    spawned = []
    real_run = compat.bounded_probe_run

    def counting_run(argv, **kwargs):
        spawned.append(list(argv))
        return real_run(argv, **kwargs)

    monkeypatch.setattr(compat, "bounded_probe_run", counting_run)
    simple = [{"field": "payload.event.type", "equals": "message"}]
    regex = [{"all": [{"field": "payload.event.channel", "regex": "^C_"}]}]

    r = client.post("/api/webhooks/preview-filters", json={"filters": simple, "sample": SAMPLE})
    assert r.status_code == 200 and r.json()["matched"] is True
    assert spawned == []

    r = client.post("/api/webhooks/preview-filters", json={"filters": regex, "sample": SAMPLE})
    assert r.status_code == 200 and r.json()["matched"] is True
    assert spawned == [preview._worker_argv()]
    # The sample travels over stdin: nothing from the request is on the worker's command line.
    assert not any("secret-text" in arg or "C_SAMPLE" in arg for arg in spawned[0])


@pytest.mark.platforms("linux")
def test_slow_regex_preview_is_killed_at_the_deadline_with_its_children(client, monkeypatch, tmp_path):
    import gateway.platforms.webhook_filter_preview as preview

    script, pids = tmp_path / "slow_worker.py", tmp_path / "pids"
    script.write_text(SLOW_WORKER, encoding="utf-8")
    monkeypatch.setattr(preview, "_worker_argv", lambda: [sys.executable, "-I", str(script), str(pids)])
    monkeypatch.setattr(preview, "PREVIEW_DEADLINE_SECONDS", 2.0)

    started = time.monotonic()
    r = client.post("/api/webhooks/preview-filters", json={"filters": [{"field": "payload.event.text", "regex": "x"}], "sample": SAMPLE})
    elapsed = time.monotonic() - started

    assert r.status_code == 422 and "took too long" in r.json()["detail"]
    assert "secret-text" not in r.text
    assert elapsed < 10
    worker_pid, grandchild_pid = map(int, pids.read_text(encoding="utf-8-sig").split())
    deadline = time.monotonic() + 5
    while (_alive(worker_pid) or _alive(grandchild_pid)) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not _alive(worker_pid) and not _alive(grandchild_pid)
