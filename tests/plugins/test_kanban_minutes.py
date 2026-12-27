"""Minute summaries must stay bound to the exact board run and never return transcript text."""

import json
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope, store_location
from plugins.kanban.dashboard.minutes import summarize_minutes
from plugins.kanban.dashboard.plugin_api import router


@pytest.fixture
def board(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    app = FastAPI()
    app.include_router(router)
    with closing(kbc.connect(board="default")) as conn, open_persistence(profile_scope(home=home)) as store:
        yield TestClient(app), conn, store


@pytest.fixture
def file_details(board):
    _, _, store = board
    (store.scope.profile_dir / "config.yaml").write_text("dashboard:\n  kanban:\n    show_progress_files: true\n")
    return board


def _detail(client, run):
    return client.get("/worker-minutes", params={"runs": run, "detail": True}).json()


def _worker(conn, store, *, profile="default", source="kanban", board="default", db=None):
    task = kb.create_task(conn, title="Example", assignee=profile)
    run = kb.claim_task(conn, task).current_run_id
    sid = SessionId(f"private-{board}-{run}")
    store.sessions.create(NewSession(session_id=sid, source=source))
    request = "kanban:" + json.dumps([board, task, run], separators=(",", ":"))
    store.admissions.admit(epoch=store.runtime.begin_epoch(instance_id=str(sid)), principal_id="owner",
                           session_id=sid, request_id=request, payload={"text": "work kanban task"})
    kb._append_event(conn, task, "owner_admitted", {
        "db": db or str(store_location(store.scope).resolve()), "session_id": sid, "request_id": request,
    }, run_id=run)
    return task, run, sid


def _tool(store, sid, at, name, **payload):
    store.messages.append(sid, NewMessage(role="tool", timestamp=at, tool_name=name, content=json.dumps(payload)))


def test_batches_only_numeric_results_at_completion_time(board):
    client, conn, store = board
    _, run, sid = _worker(conn, store)
    _, other, second = _worker(conn, store)
    store.messages.append(sid, NewMessage(role="assistant", timestamp=119, content="do not send", reasoning="private",
        tool_calls=({"id": "check", "function": {"name": "terminal", "arguments": "secret"}},)))
    store.messages.append(sid, NewMessage(role="tool", timestamp=121, tool_call_id="check",
        content=json.dumps({"exit_code": 1, "output": "/Users/private\n1 failed, 5 passed"})))
    _tool(store, sid, 125, "patch", success=True, path="/secret")
    _tool(store, sid, 184, "terminal", exit_code=0, output="ℹ pass 12\nℹ fail 0\n✓ built in 1.4s")
    _tool(store, second, 123, "read_file", content="secret")
    _tool(store, second, 125, "todo_list", summary={"completed": 1, "total": 3})
    _tool(store, second, 126, "todo_list", summary={"completed": 2, "total": 3})
    response = client.get("/worker-minutes", params={"board": "default", "runs": f"{run},{other}"})
    assert response.status_code == 200
    assert response.json() == {
        str(run): [
            {"at": 180, "facts": {"passed": 12, "built": 1}},
        ],
        str(other): [{"at": 120, "facts": {"read": 1, "completed": 2, "total": 3}}],
    }
    assert response.headers["cache-control"] == "no-store"
    assert _detail(client, run)[str(run)][1] == {"at": 120, "facts": {"failed": 1, "passed": 5, "changed": 1}}
    assert client.get("/worker-minutes", params={"runs": f"{run},{other}", "detail": True}).status_code == 400


def test_only_the_latest_hundred_messages_contribute_to_progress(file_details):
    client, conn, store = file_details
    _, run, sid = _worker(conn, store)
    _tool(store, sid, 60, "terminal", exit_code=0, output="8 passed")
    _tool(store, sid, 120, "patch", success=True, files_modified=["/src/pricing.py"])
    store.messages.append_batch(sid, [NewMessage(role="user", timestamp=121, content="private") for _ in range(98)])
    _tool(store, sid, 180, "terminal", exit_code=0, output="build successful")
    assert _detail(client, run) == {
        str(run): [
            {"at": 180, "facts": {"built": 1}},
            {"at": 120, "facts": {"changed": 1}, "files": {"changed": ["pricing.py"]}},
        ],
    }


def test_only_admitted_kanban_sessions_in_the_right_profile_and_board(board):
    client, conn, store = board
    runs = []
    for mismatch in ({"source": "cli"}, {"db": "/elsewhere/state.db"}, {"board": "other"}, {"profile": "missing"}):
        _, run, sid = _worker(conn, store, **mismatch)
        _tool(store, sid, 125, "read_file", content="private")
        runs.append(str(run))
    assert client.get("/worker-minutes", params={"runs": ",".join(runs)}).json() == {}


def test_board_receipt_alone_cannot_point_to_an_unrelated_kanban_session(board):
    client, conn, store = board
    task, run, _ = _worker(conn, store)
    _, other, sid = _worker(conn, store)
    _tool(store, sid, 125, "terminal", exit_code=0, output="8 passed")
    kb._append_event(conn, task, "owner_admitted", {
        "db": str(store_location(store.scope).resolve()), "session_id": sid,
        "request_id": "kanban:" + json.dumps(["default", task, run], separators=(",", ":")),
    }, run_id=run)
    assert client.get("/worker-minutes", params={"runs": f"{run},{other}"}).json() == {
        str(other): [{"at": 120, "facts": {"passed": 8}}],
    }


def test_named_and_active_boards_keep_same_numbered_runs_separate(board):
    client, conn, store = board
    _, run, first = _worker(conn, store)
    _tool(store, first, 125, "terminal", exit_code=0, output="8 passed")
    kb.create_board("second")
    with closing(kbc.connect(board="second")) as other:
        _, second_run, second = _worker(other, store, board="second")
        _tool(store, second, 125, "terminal", exit_code=1, output="1 failed")
    assert run == second_run
    with kb.scoped_current_board("second"):
        assert client.get("/worker-minutes", params={"runs": run}).json() == {
            str(run): [{"at": 120, "facts": {"failed": 1}}],
        }
        assert client.get("/worker-minutes", params={"runs": run, "board": "default"}).json() == {
            str(run): [{"at": 120, "facts": {"passed": 8}}],
        }


def test_retry_does_not_inherit_the_previous_workers_minute(board):
    client, conn, store = board
    task, first, sid = _worker(conn, store)
    _tool(store, sid, 125, "patch", success=True)
    assert kb.reclaim_task(conn, task)
    second = kb.claim_task(conn, task).current_run_id
    assert second != first
    assert _detail(client, first) == {}
    assert client.get("/worker-minutes", params={"runs": first}).json() == {}
    for url in ("/board", "/board?cards=compact"):
        columns = client.get(url).json()["columns"]
        running = next(c for c in columns if c["name"] == "running")
        assert running["tasks"][0]["minutes_run_id"] == second
    assert client.get("/worker-minutes", params={"runs": second}).json() == {}
    assert kb.complete_task(conn, task, summary="finished", fire_lifecycle_hook=False)
    assert client.get(f"/tasks/{task}").json()["task"]["minutes_run_id"] == second
    assert _detail(client, first) == {}


def test_bad_input_and_unconfirmed_changes(board):
    client, conn, store = board
    _, run, sid = _worker(conn, store)
    _tool(store, sid, 125, "patch", path="/private")
    _tool(store, sid, 128, "terminal", output="✓ built in 2s", exit_code=1)
    _tool(store, sid, 129, "unknown_private_tool", output="7 passed")
    assert client.get("/worker-minutes", params={"runs": run}).json() == {
        str(run): [{"at": 120, "facts": {"errors": 1}}],
    }
    for invalid in ("-1", "3,abc", "1" * 25, ",".join(["1"] * 65)):
        assert client.get("/worker-minutes", params={"runs": invalid}).status_code == 422


def test_file_outcomes_use_basenames_and_ignore_no_ops_and_sensitive_names(file_details):
    client, conn, store = file_details
    _, run, sid = _worker(conn, store)
    _tool(store, sid, 119, "patch", success=True, no_change=True, files_modified=["unchanged.py"])
    _tool(store, sid, 122, "patch", success=True, diff="private source", files_modified=[
        "/Users/dev/.worktrees/project/ticket.ts", "src/ticket.ts", "test/ticket.test.ts", "old.ts",
        "keys/credentials.json", "/private/.env", "token.txt", "key.pem", "a\npassword.js",
        "/home/dev/.kube/config.yaml", "secrets/team.json", "../client.py", "https://example.test/account.json", r"C:\work\credentials\client.yaml"],
        files_created=["test/ticket.test.ts"], files_deleted=["old.ts"])
    _tool(store, sid, 123, "write_file", verified=True, resolved_path=r"C:\private\styles.css",
          lint={"status": "error", "output": "private"})
    _tool(store, sid, 182, "terminal", exit_code=1, output=" FAIL  tests/ticket.test.ts > secret\n1 failed, 5 passed")
    assert _detail(client, run) == {
        str(run): [
            {"at": 180, "facts": {"failed": 1, "passed": 5}, "files": {"failed": ["ticket.test.ts"]}},
            {"at": 120, "facts": {"changed": 2, "lintFailed": 1}, "files": {
                "created": ["ticket.test.ts"], "deleted": ["old.ts"], "changed": ["ticket.ts", "styles.css"],
            }},
        ],
    }


def test_reads_match_call_ids_and_search_results_exclude_snippets(file_details):
    client, conn, store = file_details
    _, run, sid = _worker(conn, store)
    calls = ({"id": tag, "function": {"name": "read_file", "arguments": json.dumps({"path": f"/src/{tag}.py"})}}
             for tag in ("models", "ui"))
    store.messages.append(sid, NewMessage(role="assistant", timestamp=119, content="", tool_calls=tuple(calls)))
    store.messages.append(sid, NewMessage(role="tool", timestamp=121, tool_call_id="ui", content="secret"))
    _tool(store, sid, 123, "search_files", total_count=4, total_count_is_lower_bound=True,
          matches=[{"path": "/private/views.py", "content": "secret", "line": 8}])
    _tool(store, sid, 180, "search_files", total_count=0)
    assert _detail(client, run) == {
        str(run): [
            {"at": 180, "facts": {"matches": 0}},
            {"at": 120, "facts": {"read": 1, "matches": 4, "atLeast": 1},
             "files": {"read": ["ui.py"], "matches": ["views.py"]}},
        ],
    }


def test_playwright_results_ignore_echoed_code_and_replace_console_snapshots(board):
    client, conn, store = board
    _, run, sid = _worker(conn, store)
    console = "mcp__playwright__browser_console_messages"
    _tool(store, sid, 61, console, result="### Ran Playwright code\nTotal messages: 2 (Errors: 2, Warnings: 0)")
    _tool(store, sid, 62, "mcp__playwright__browser_click", result="### Page\nprivate")
    _tool(store, sid, 120, console, result="### Result\nTotal messages: 3 (Errors: 1, Warnings: 2)")
    _tool(store, sid, 122, console, result="### Result\nTotal messages: 1 (Errors: 0, Warnings: 0)")
    _tool(store, sid, 123, "mcp__playwright__browser_take_screenshot",
          result="### Result\n- [Screenshot of viewport](/private/screenshot.png)\n### Ran Playwright code")
    _tool(store, sid, 124, "mcp__playwright__browser_find", result='### Result\nFound 1 match for "private":')
    _tool(store, sid, 125, "web_search", success=True, data={"web": [{"title": "private"}]})
    assert client.get("/worker-minutes", params={"runs": run}).json() == {
        str(run): [{"at": 120, "facts": {
            "consoleErrors": 0, "consoleWarnings": 0, "screenshots": 1, "elements": 1, "sources": 1,
        }}],
    }


def test_kanban_and_subtasks_require_confirmation(board):
    client, conn, store = board
    _, run, sid = _worker(conn, store)
    _tool(store, sid, 61, "kanban_complete", ok=False, error="private")
    _tool(store, sid, 62, "kanban_block", ok=True, status="todo")
    _tool(store, sid, 63, "delegate_task", status="dispatched", count=3)
    _tool(store, sid, 120, "delegate_task", results=[
        {"status": "completed", "summary": "private"}, {"status": "failed"}, {"status": "unknown"},
    ])
    _tool(store, sid, 121, "kanban_block", ok=True, status="blocked")
    _tool(store, sid, 180, "kanban_comment", ok=True)
    _tool(store, sid, 181, "kanban_complete", ok=True)
    assert _detail(client, run) == {
        str(run): [
            {"at": 180, "facts": {"cardDone": 1, "commented": 1}},
            {"at": 120, "facts": {"blocked": 1, "subtasksDone": 1, "subtasksFailed": 1}},
            {"at": 60, "facts": {"errors": 1, "delegated": 3}},
        ],
    }


def test_git_diff_and_commit_require_matching_output_and_never_expose_messages(file_details):
    client, conn, store = file_details
    _, run, sid = _worker(conn, store)
    for i, (command, output) in enumerate((
        ("cat example.txt", "[main 1234567] private\n 4 files changed"),
        ("git diff --stat", " 2 files changed, 14 insertions(+), 1 deletion(-)"),
        ("git commit -m private", "[main 1234567] private\n 1 file changed, 3 deletions(-)"),
    )):
        call = {"id": str(i), "function": {"name": "terminal", "arguments": json.dumps({"command": command})}}
        store.messages.append(sid, NewMessage(role="assistant", timestamp=60*(i+1), content="", tool_calls=(call,)))
        store.messages.append(sid, NewMessage(role="tool", timestamp=60*(i+1)+1, tool_call_id=str(i),
                                              content=json.dumps({"exit_code": 0, "output": output})))
    _tool(store, sid, 242, "terminal", exit_code=2, output="src/app.ts(21,4): error TS1234: private")
    _tool(store, sid, 244, "search_files", total_count=1, matches_text="src/app.ts\n  21: private.py")
    assert _detail(client, run) == {
        str(run): [
            {"at": 240, "facts": {"errors": 1, "matches": 1},
             "files": {"failed": ["app.ts:21 (TS1234)"], "matches": ["app.ts"]}},
            {"at": 180, "facts": {"committed": 1, "diffFiles": 1, "added": 0, "removed": 3}},
            {"at": 120, "facts": {"diffFiles": 2, "added": 14, "removed": 1}},
        ],
    }


def test_terminal_search_paths_empty_browser_results_and_kanban_dependencies(file_details):
    client, conn, store = file_details
    _, run, sid = _worker(conn, store)
    call = {"id": "q", "function": {"name": "terminal", "arguments": json.dumps({"command": "rg -n private src"})}}
    store.messages.append(sid, NewMessage(role="assistant", timestamp=60, content="", tool_calls=(call,)))
    store.messages.append(sid, NewMessage(role="tool", timestamp=61, tool_call_id="q", content=json.dumps({
        "exit_code": 0, "output": "/hidden/src/ui.ts:18:12 passed\nsrc/ui.ts:21:value\nkeys/credentials.json:1:value",
    })))
    _tool(store, sid, 120, "kanban_show", unsatisfied_parents=[{"title": "private"}, {"title": "internal"}])
    _tool(store, sid, 182, "mcp__playwright__browser_find", result='### Result\nNo matches found for "private".')
    assert _detail(client, run) == {
        str(run): [
            {"at": 180, "facts": {"elements": 0}},
            {"at": 120, "facts": {"openParents": 2}},
            {"at": 60, "facts": {"searched": 1}, "files": {"matches": ["ui.ts"]}},
        ],
    }


def test_search_without_matches_is_not_a_failed_check(board):
    client, conn, store = board
    _, run, sid = _worker(conn, store)
    call = {"id": "q", "function": {"name": "terminal", "arguments": '{"command":"rg missing src"}'}}
    store.messages.append(sid, NewMessage(role="assistant", timestamp=60, content="", tool_calls=(call,)))
    store.messages.append(sid, NewMessage(role="tool", timestamp=61, tool_call_id="q",
                                         content='{"exit_code":1,"output":""}'))
    assert client.get("/worker-minutes", params={"runs": run}).json() == {
        str(run): [{"at": 60, "facts": {"matches": 0}}],
    }


@pytest.mark.parametrize("config", ["{}", 'dashboard: {kanban: {show_progress_files: "true"}}',
                                    "dashboard: {kanban: {show_progress_files: 1}}", "dashboard: invalid"])
def test_file_names_require_server_opt_in(board, config):
    client, conn, store = board
    (store.scope.profile_dir / "config.yaml").write_text(config)
    _, run, sid = _worker(conn, store)
    _tool(store, sid, 125, "patch", success=True, files_modified=["/project/billing.py"])
    response = client.get("/worker-minutes", params={"runs": run, "detail": True, "show_progress_files": True})
    assert response.json() == {str(run): [{"at": 120, "facts": {"changed": 1}}]}


def test_same_run_number_uses_the_current_homes_store_and_file_preference(file_details, tmp_path, monkeypatch):
    client, conn, store = file_details
    _, run, sid = _worker(conn, store)
    _tool(store, sid, 125, "patch", success=True, files_modified=["/project/billing.py"])
    first = _detail(client, run)
    assert first[str(run)][0]["files"] == {"changed": ["billing.py"]}
    with monkeypatch.context() as other:
        home = tmp_path / "second" / ".hermes"
        home.mkdir(parents=True)
        other.setenv("HERMES_HOME", str(home))
        other.setattr(Path, "home", lambda: home.parent)
        with closing(kbc.connect(board="default")) as second, open_persistence(profile_scope(home=home)) as worker:
            _, second_run, second_sid = _worker(second, worker)
            assert second_run == run
            _tool(worker, second_sid, 185, "patch", success=True, files_modified=["/project/other.py"])
            assert _detail(client, run) == {str(run): [{"at": 180, "facts": {"changed": 1}}]}
    assert _detail(client, run) == first


def test_only_detail_shows_names_and_the_last_completed_run(file_details):
    client, conn, store = file_details
    task, run, sid = _worker(conn, store)
    _tool(store, sid, 125, "patch", success=True, files_modified=["/project/billing.py"])
    assert client.get("/worker-minutes", params={"runs": run}).json() == {
        str(run): [{"at": 120, "facts": {"changed": 1}}],
    }
    assert kb.complete_task(conn, task, summary="finished", fire_lifecycle_hook=False)
    assert client.get("/worker-minutes", params={"runs": run}).json() == {}
    assert _detail(client, run)[str(run)][0]["files"] == {"changed": ["billing.py"]}


@pytest.mark.parametrize("reads,tail", [(24, 0), (1, 25), (101, 0)])
def test_latest_minute_backfills_dense_minutes_and_quiet_tails(board, reads, tail):
    client, conn, store = board
    _, run, sid = _worker(conn, store)
    store.messages.append_batch(sid, [
        *[NewMessage(role="tool", timestamp=120, tool_name="read_file", content="{}") for _ in range(reads)],
        *[NewMessage(role="assistant", timestamp=181, content="private") for _ in range(tail)],
    ])
    latest = client.get("/worker-minutes", params={"runs": run}).json()
    assert latest == _detail(client, run) == {str(run): [{"at": 120, "facts": {"read": min(reads, 100)}}]}


def test_unrenderable_date_and_truncated_test_output_are_skipped(board):
    client, conn, store = board
    _, run, sid = _worker(conn, store)
    _tool(store, sid, 60, "terminal", output="3 passed", exit_code=0)
    _tool(store, sid, 120, "terminal", output="x" * 50_000 + " 7 passed", exit_code=1)
    row = store.messages.read_transcript(sid)[0]
    assert summarize_minutes([replace(row, timestamp=9_000_000_000_000)]) == []
    assert _detail(client, run) == {str(run): [{"at": 60, "facts": {"passed": 3}}]}


def test_long_tool_call_is_paired_across_pages_and_grep_keeps_build_results(board):
    client, conn, store = board
    _, run, sid = _worker(conn, store)
    call = {"id": "build", "function": {"name": "terminal", "arguments": '{"command":"npm test | grep passed"}'}}
    store.messages.append(sid, NewMessage(role="assistant", timestamp=60, content="", tool_calls=(call,)))
    store.messages.append_batch(sid, [NewMessage(role="assistant", timestamp=61, content="") for _ in range(14)])
    _tool(store, sid, 120, "read_file")
    store.messages.append(sid, NewMessage(role="tool", timestamp=121, tool_call_id="build",
        content=json.dumps({"exit_code": 0, "output": "src/ui.ts:21:12 passed\n5 passed"})))
    latest = client.get("/worker-minutes", params={"runs": run}).json()
    assert latest == _detail(client, run) == {str(run): [{"at": 120, "facts": {"read": 1, "passed": 5}}]}
