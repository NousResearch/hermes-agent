"""Targeted todo operations: start / done / drop / append / view."""

import json

import pytest

from tools.todo_tool import TODO_SCHEMA, TodoStore, todo_tool


def _plan(store):
    store.write([
        {"id": "1", "content": "Read config", "status": "in_progress"},
        {"id": "2", "content": "Patch parser", "status": "pending"},
        {"id": "3", "content": "Run tests", "status": "pending"},
    ])
    return store


@pytest.fixture
def store():
    return _plan(TodoStore())


def _call(store, **args):
    return json.loads(todo_tool(store=store, **args))


def _statuses(store):
    return {i["id"]: i["status"] for i in store.read()}


def test_done_by_text_completes_and_starts_the_next_pending(store):
    out = _call(store, op="done", task="Read config")
    assert _statuses(store) == {"1": "completed", "2": "in_progress", "3": "pending"}
    assert out["active"] == {"id": "2", "content": "Patch parser"}
    assert out["summary"]["completed"] == 1


def test_done_by_id_and_by_list(store):
    _call(store, op="done", task=["1", "Patch parser"])
    assert _statuses(store) == {"1": "completed", "2": "completed", "3": "in_progress"}


def test_drop_cancels_and_advances(store):
    _call(store, op="drop", task="1")
    assert _statuses(store) == {"1": "cancelled", "2": "in_progress", "3": "pending"}


def test_start_moves_the_single_in_progress_pointer(store):
    _call(store, op="start", task="Run tests")
    statuses = _statuses(store)
    assert statuses["3"] == "in_progress"
    assert list(statuses.values()).count("in_progress") == 1


def test_start_rejects_several_tasks(store):
    before = store.read()
    out = _call(store, op="start", task=["1", "2"])
    assert "only one item" in out["error"]
    assert store.read() == before


def test_append_adds_pending_items_with_fresh_ids(store):
    out = _call(store, op="append", items=["Write changelog", "Open PR"])
    added = [i for i in out["todos"] if i["content"] in {"Write changelog", "Open PR"}]
    assert [i["status"] for i in added] == ["pending", "pending"]
    ids = [i["id"] for i in out["todos"]]
    assert len(ids) == len(set(ids))


def test_append_under_a_parent(store):
    _call(store, op="append", items=["Fix tokenizer"], parent="2")
    child = next(i for i in store.read() if i["content"] == "Fix tokenizer")
    assert child["parent"] == "2"


def test_a_batch_with_any_unknown_task_changes_nothing(store):
    before = store.read()
    revision = store.snapshot()["revision"]
    out = _call(store, op="done", task=["Read config", "Deploy"])
    assert "'Deploy' not found" in out["error"]
    # The error lists what is open so the retry can name it exactly.
    assert "Open items:" in out["error"] and "Patch parser" in out["error"]
    assert store.read() == before
    assert store.snapshot()["revision"] == revision


def test_ambiguous_text_must_use_the_id():
    store = TodoStore()
    store.write([
        {"id": "a", "content": "Run tests", "status": "pending"},
        {"id": "b", "content": "Run tests", "status": "pending"},
    ])
    out = json.loads(todo_tool(op="done", task="Run tests", store=store))
    assert "use the id" in out["error"]


def test_duplicate_append_is_an_error(store):
    out = _call(store, op="append", items=["Run tests"])
    assert "already exists" in out["error"]


def test_view_reads_without_a_new_revision(store):
    revision = store.snapshot()["revision"]
    out = _call(store, op="view")
    assert out["revision"] == revision
    assert len(out["todos"]) == 3


def test_op_and_todos_together_is_rejected(store):
    out = _call(store, op="done", task="1", todos=[])
    assert "not both" in out["error"]


def test_unknown_op_is_rejected(store):
    out = _call(store, op="finish", task="1")
    assert "Unknown op" in out["error"]


def test_every_write_bumps_the_revision_once(store):
    revision = store.snapshot()["revision"]
    _call(store, op="done", task="1")
    assert store.snapshot()["revision"] == revision + 1


def test_op_results_keep_the_full_list_shape_clients_read(store):
    """UI clients (todo.updated, ACP, Conduit) read todos + revision + summary."""
    out = _call(store, op="done", task="1")
    assert set(out) >= {"todos", "revision", "summary"}
    assert {"id", "content", "status"} <= set(out["todos"][0])


def test_schema_offers_every_op_the_store_accepts():
    from tools.todo_tool import TODO_OPS

    props = TODO_SCHEMA["parameters"]["properties"]
    assert props["op"]["enum"] == list(TODO_OPS)
    assert TODO_SCHEMA["parameters"]["required"] == []
