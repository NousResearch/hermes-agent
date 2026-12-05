"""A finite chat resumes through the real gateway without receiving its display transcript."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import pytest

from persistence_assembly import open_persistence, open_persistence_reader, profile_scope
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.test_normal_runtime_boot import control
from tests.waiting import wait_until


@pytest.mark.platforms("posix")
def test_stream_json_resumes_history_larger_than_the_websocket_limit(tmp_path, model_peer):
    home = tmp_path / "state"
    home.mkdir(mode=0o700)
    user = tmp_path / "user"
    user.mkdir()
    root = Path(__file__).resolve().parents[2]
    model_url = f"http://127.0.0.1:{model_peer.server_port}/v1"
    (home / "config.yaml").write_text(json.dumps({
        "gateway": {"multiplex_profiles": False},
        "model": {"provider": "custom", "default": "local-wire-stub", "base_url": model_url},
        "auxiliary": {"title_generation": {"enabled": False}},
    }), encoding="utf-8")
    env = {key: os.environ[key] for key in ("PATH", "LANG", "TZ") if key in os.environ}
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               PYTHONUNBUFFERED="1", OPENAI_API_KEY="loopback-only", OPENAI_BASE_URL=model_url)
    sid = "20261128_000000_large"
    prior_context = "The previous turn's standing instruction was to preserve the journal."
    large_display = "large display row " + "x" * (9 * 1024 * 1024)
    prompt = "WS_SHARED continue after resuming"
    query = tmp_path / "query.txt"
    query.write_text(prompt, encoding="utf-8")
    with open_persistence(profile_scope(home=home)) as store:
        seed_session(store, sid, "cli")
        seed_messages(store, sid, {"role": "user", "content": large_display, "api_content": prior_context},
                      {"role": "assistant", "content": "Acknowledged the standing instruction."})

    log_path = tmp_path / "gateway.log"
    with log_path.open("w", encoding="utf-8") as log:
        daemon = subprocess.Popen([sys.executable, "-m", "gateway.run"], cwd=root, env=env,
                                  stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:
            def ready():
                assert daemon.poll() is None, log_path.read_text(encoding="utf-8")
                try:
                    return control(home, "identify").get("state") == "ready"
                except (OSError, ValueError):
                    return False

            wait_until(ready, timeout=40, what="isolated gateway readiness")
            result = subprocess.run([
                sys.executable, "-m", "hermes_cli.main", "--cli", "chat", "--resume", sid,
                "--query-file", str(query), "--format", "stream-json",
            ], env=env, cwd=tmp_path, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=90, check=False)
            assert result.returncode == 0, result.stderr
            terminal = json.loads(result.stdout.splitlines()[-1])
            assert terminal["type"] == "result" and terminal["session_id"] == sid
            assert terminal["exit_code"] == 0 and terminal["text"] == "LOCAL_ACK_WS_SHARED"
            assert "large display row" not in result.stdout
            assert len(model_peer.requests) == 1
            history = model_peer.requests[0]["messages"]
            assert any(row.get("content") == prior_context for row in history)
            assert sum(row.get("content") == prompt for row in history) == 1
            with open_persistence_reader(home) as store:
                messages = transcript_rows(store, sid)
            assert sum(row.get("content") == prompt for row in messages) == 1
            assert messages[0]["content"] == large_display
        finally:
            if daemon.poll() is None:
                daemon.send_signal(signal.SIGINT)
                try:
                    daemon.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    daemon.kill()
                    daemon.wait(timeout=5)
