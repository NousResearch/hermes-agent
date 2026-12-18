"""Public dispatch/restart diagnostics for an owner lost before any child finishes."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_a_refused_duplicate_id_leaves_the_original_recovery_report(tmp_path):
    """A second background call whose transcript ID repeats a running one is refused without running, and
    once the owner exits, recovery still reports the original task's goal and progress, not the refusal."""
    repo = str(Path(__file__).resolve().parents[2])
    out = tmp_path / "out.json"
    env = {**os.environ, "HERMES_HOME": str(tmp_path), "PYTHONPATH": repo, "REPRO_OUT": str(out)}
    (tmp_path / "config.yaml").write_text("delegation:\n  independent_completions: true\n", encoding="utf-8")
    producer = r'''
import json, os, threading, uuid
from pathlib import Path
from unittest.mock import MagicMock
import agent.subagents.live_log as live
import agent.subagents.spawn as dt
from agent.subagents import routes
parent = MagicMock()
parent._delegate_depth = 0
parent.session_id = "duplicate-parent"
parent._interrupt_requested = False
parent._active_children = []
parent._active_children_lock = None
started, blocked, turns = threading.Event(), threading.Event(), []
def child(**kw):
    turns.append(kw)
    started.set()
    blocked.wait(60)
def build(**kw):
    c = MagicMock()
    c._delegate_role = "leaf"
    c._subagent_id = "duplicate-child"
    return c
dt._build_child_agent = build
dt._run_single_child = child
routes._resolve_delegation_credentials = lambda *a, **k: dict(
    model="m", provider=None, base_url=None, api_key=None, api_mode=None, command=None, args=None)
fixed = uuid.UUID("deadbeef" + "0" * 24)  # both calls draw the same eight hex digits
live.uuid = type("FixedUuid", (), {"uuid4": staticmethod(lambda: fixed)})
first = json.loads(dt.delegate_task(goal="original task", background=True, parent_agent=parent))
assert first["status"] == "dispatched", first
assert started.wait(10), "child did not start"
directory = Path(first["live_transcripts"][0]).parent
before = {p.name: p.read_bytes() for p in directory.iterdir()}
second = json.loads(dt.delegate_task(goal="duplicate task", background=True, parent_agent=parent))
Path(os.environ["REPRO_OUT"]).write_text(json.dumps({
    "second": second, "turns": len(turns),
    "unchanged": before == {p.name: p.read_bytes() for p in directory.iterdir()}}), encoding="utf-8")
os._exit(0)
'''
    first = subprocess.run([sys.executable, "-c", producer], cwd=repo, env=env,
                           text=True, capture_output=True, timeout=30, check=False)
    assert first.returncode == 0, first.stdout + first.stderr
    produced = json.loads(out.read_text(encoding="utf-8"))
    assert produced["second"]["reason"] == "admission_failed" and produced["turns"] == 1
    assert produced["unchanged"]
    consumer = r'''
import json, queue
from agent.subagents import background as ad
q = queue.Queue()
print(json.dumps([q.get_nowait() for _ in range(ad.restore_undelivered_completions(q))]))
'''
    second = subprocess.run([sys.executable, "-c", consumer], cwd=repo, env=env,
                            text=True, capture_output=True, timeout=20, check=False)
    assert second.returncode == 0, second.stdout + second.stderr
    [event] = json.loads(second.stdout.strip().splitlines()[-1])
    [tail] = event["transcript_tails"].values()
    assert "original task" in tail
    assert "duplicate task" not in tail and "was not started" not in tail


@pytest.mark.parametrize("split,missing_writer", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("isolated", [False, True])
def test_unfinished_delegation_recovery_keeps_transcript_locator(tmp_path, split, missing_writer, isolated):
    repo = str(Path(__file__).resolve().parents[2])
    handle_path = tmp_path / "dispatch.json"
    env = {**os.environ, "HERMES_HOME": str(tmp_path), "PYTHONPATH": repo,
           "REPRO_HANDLE": str(handle_path), "REPRO_SPLIT": str(int(split)),
           "REPRO_MISSING": str(int(missing_writer))}
    (tmp_path / 'config.yaml').write_text('delegation:\n  independent_completions: true\n', encoding='utf-8')
    # The owner's git state comes from a throwaway repo: a CI checkout carries a repo-local
    # includeIf credential include, on which internal git deliberately refuses to run.
    owner = tmp_path / "owner"
    owner.mkdir()
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-C", str(owner)]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "init"], check=True)
    (owner / "dirty.txt").write_text("x", encoding="utf-8")
    producer = r'''
import json, os, threading
from pathlib import Path
from unittest.mock import MagicMock
import agent.subagents.spawn as dt
from agent.subagents import routes
parent = MagicMock()
parent._delegate_depth = 0
parent.session_id = "diagnostic-parent"
parent._interrupt_requested = False
parent._active_children = []
parent._active_children_lock = None
started = threading.Event()
blocked = threading.Event()
def child(**kw):
    started.set()
    blocked.wait(60)
def build(**kw):
    c = MagicMock()
    c._delegate_role = "leaf"
    c._subagent_id = "diagnostic-child"
    return c
creds = dict(model="m", provider=None, base_url=None, api_key=None,
             api_mode=None, command=None, args=None)
dt._build_child_agent = build
dt._run_single_child = child
routes._resolve_delegation_credentials = lambda *a, **k: creds
if os.environ['REPRO_MISSING'] == '1':
    import agent.subagents.live_log as live
    original = live.create_live_transcripts
    def missing(*args, **kwargs):
        ident, writers, paths = original(*args, **kwargs)
        writers[0] = None
        return ident, writers, paths[1:]
    live.create_live_transcripts = missing
kwargs = {'tasks': [{'goal': 'first diagnostic task'}, {'goal': 'second diagnostic task'}]} if os.environ['REPRO_SPLIT'] == '1' else {'goal': 'unfinished diagnostic task'}
handle = json.loads(dt.delegate_task(**kwargs, background=True, parent_agent=parent))
assert handle["status"] == "dispatched", handle
assert started.wait(10), "child did not start"
Path(os.environ["REPRO_HANDLE"]).write_text(json.dumps(handle), encoding="utf-8")
os._exit(0)
'''
    launch = dict(env, TERMINAL_ENV="docker", TERMINAL_CONTAINER_PERSISTENT="false") if isolated else env
    first = subprocess.run([sys.executable, "-c", producer], cwd=owner, env=launch,
                           text=True, capture_output=True, timeout=30, check=False)
    assert first.returncode == 0, first.stdout + first.stderr
    handle = json.loads(handle_path.read_text(encoding="utf-8"))
    transcripts = handle.get("live_transcripts", [])
    assert bool(transcripts) != isolated
    assert all(Path(path).is_file() for path in transcripts)
    consumer = r'''
import json, queue
from agent.subagents import background as ad
from terminal_backends.process_registry import format_process_notification
q = queue.Queue()
count = ad.restore_undelivered_completions(q)
events = [q.get_nowait() for _ in range(count)]
print(json.dumps([{"event": event, "message": format_process_notification(event)} for event in events]))
'''
    second = subprocess.run([sys.executable, "-c", consumer], cwd=repo, env=env,
                            text=True, capture_output=True, timeout=20, check=False)
    assert second.returncode == 0, second.stdout + second.stderr
    restored = json.loads(second.stdout.strip().splitlines()[-1])
    assert len(restored) == (2 if split else 1)
    by_index = {}
    for item in restored:
        event = item['event']
        assert event["status"] == "unknown"
        assert event["last_known_status"] == "running"
        assert "running" in item["message"]
        assert not event.get("summary")
        paths = event['task_transcripts']
        assert len(paths) <= 1
        for index, path in paths.items():
            assert Path(path).is_file()
            assert (path in item['message']) != isolated
            if isolated:
                assert "tail -f me" not in item['message']
            assert Path(path).name == f'task-{index}.log'
            assert index not in by_index
            by_index[index] = path
        for path in transcripts:
            assert (path in item['message']) == (path in paths.values())
        # #116000: the event itself carries what the parent needs to continue — the verbatim
        # transcript tail per task and the owner's git state — on both renderers (single/batch).
        tails = event.get("transcript_tails") or {}
        assert set(tails) == set(paths)
        for index, tail in tails.items():
            assert "kickoff" in tail and tail in item["message"]
        assert "uncommitted file(s)" in event["git_state_hint"]
        assert event["git_state_hint"] in item["message"]
    assert set(by_index) == ({'1'} if missing_writer else {'0', '1'} if split else {'0'})
    if not isolated:
        assert set(by_index.values()) == set(transcripts)
