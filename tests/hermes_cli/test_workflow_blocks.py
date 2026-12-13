"""Workflow extension contracts against a disposable profile and the real checkpoint store."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from agent.runtime_scope import bind_profile_scope
from hermes_cli.plugins import PluginContext, PluginManifest, get_plugin_manager
from hermes_cli.web_routers.workflows import workflow_blocks
from hermes_cli.workflows import runner
from hermes_cli.workflows.graph import parse
from hermes_cli.workflows.loops import occurrence_id
from hermes_cli.workflows.store import Store
from hermes_constants import get_hermes_home


def graph(name="inbox"):
    def block(key, kind):
        return {
            "id": key,
            "kind": "plugin_" + kind,
            "config": {"block": "mail:" + key, "version": 1},
        }

    return {
        "name": "Inbox",
        "id": name,
        "scenario": {
            "version": 1,
            "steps": [
                block("new", "trigger"),
                block("shipping", "condition"),
                block("track", "action"),
            ],
            "edges": [
                {"source": "new", "target": "shipping"},
                {"source": "shipping", "sourceHandle": "true", "target": "track"},
            ],
        },
    }


@pytest.fixture
def inbox(monkeypatch):
    manager = get_plugin_manager()
    monkeypatch.setattr(manager, "_discovered", True)
    ctx = PluginContext(PluginManifest(name="mail"), manager)
    calls = []

    def track(data, origin):
        calls.append((get_hermes_home(), data["payload"], origin))
        return {"tracked": True}

    handles = [
        ctx.register_workflow_block(
            "new",
            kind="trigger",
            title="New message",
            icon="mail",
            fields={"subject": "string"},
        ),
        ctx.register_workflow_block(
            "shipping",
            kind="condition",
            title="Shipped",
            handler=lambda data, origin: data["inputs"]["new"]["subject"] == "Shipped",
        ),
        ctx.register_workflow_block(
            "track",
            kind="action",
            title="Track",
            fields={"tracked": "boolean"},
            handler=track,
        ),
    ]
    store = Store(get_hermes_home())
    store.save(graph())
    monkeypatch.setattr(runner, "dispatch", lambda home, run_id: None)
    yield ctx, store, calls, handles
    for handle in handles:
        handle.dispose()


def send(ctx, subject="Shipped", workflow="inbox", delivery="account-1:message-1"):
    return ctx.deliver_workflow_trigger(
        "new", workflow=workflow, delivery=delivery, payload={"subject": subject}
    )


def test_catalog_and_durable_delivery_across_concurrent_retries(inbox):
    ctx, store, calls, _ = inbox
    assert ctx.workflow_targets("new") == [{"id": "inbox", "name": "Inbox"}]
    catalog = workflow_blocks()
    entry = next(b for b in catalog if b["block"] == "mail:new")
    assert entry["fields"] == {"subject": "string"}
    assert entry["icon"] == "mail"
    assert "icon" not in next(b for b in catalog if b["block"] == "mail:track")
    assert all("handler" not in b and "owner" not in b for b in catalog)
    with ThreadPoolExecutor(3) as pool:
        ids = list(pool.map(send, [ctx] * 3))
    assert len(set(ids)) == len(store.history("inbox")) == 1
    home = store.root.parent
    runner.advance(home, ids[0])
    state = store.read(ids[0])
    assert state["status"] == "completed"
    assert state["nodes"]["track"]["output"] == {"tracked": True}
    assert send(ctx) == ids[0]
    runner.advance(home, ids[0])
    assert len(calls) == 1
    assert calls[0][0] == home
    assert calls[0][2]["source"] == "plugin_trigger:mail:new:1:inbox"
    store.save(graph("second"))
    assert send(ctx, workflow="second") != ids[0]


def loop_graph(nested):
    """Route each item directly to the action, optionally through an inner loop."""
    doc = graph()
    trigger, _, action = doc["scenario"]["steps"]
    each = {"id": "each", "kind": "loop", "config": {"path": "payload.items"}}
    steps = [trigger, each]
    edges = [{"source": "new", "target": "each"}]
    if nested:
        steps.append(
            {"id": "inner", "kind": "loop", "config": {"path": "outputs.each.item"}}
        )
        edges.append({"source": "each", "target": "inner", "sourceHandle": "item"})
    edges.append({"source": steps[-1]["id"], "target": "track", "sourceHandle": "item"})
    doc["scenario"].update(steps=[*steps, action], edges=edges)
    return doc


def deliver_items(ctx, nested=False):
    items = ["same", "same"]
    return ctx.deliver_workflow_trigger(
        "new",
        workflow="inbox",
        delivery="one-message",
        payload={
            "subject": "Shipped",
            "items": [items, items] if nested else items,
            "occurrence_id": "untrusted",
        },
    )


@pytest.mark.parametrize("nested", [False, True], ids=["serial", "nested"])
def test_identical_items_have_distinct_plugin_occurrences(inbox, nested):
    ctx, store, calls, _ = inbox
    store.save(loop_graph(nested))
    run = deliver_items(ctx, nested)
    home = store.root.parent
    runner.advance(home, run)
    saved = Store(home).read(run)
    assert saved["status"] == "completed"
    assert deliver_items(ctx, nested) == run
    runner.advance(home, run)
    origins = [origin for _, _, origin in calls]
    assert len(origins) == (4 if nested else 2)
    assert all(o["run_id"] == run and o["step"] == "track" for o in origins)
    ids = [o["occurrence_id"] for o in origins]
    assert len(set(ids)) == len(origins)
    assert "untrusted" not in ids

    # Reconstruct each ID from the archived checkpoint without calling the plugin.
    frames = saved["loops"]["each"]["iterations"]
    if nested:
        frames = [
            item for frame in frames for item in frame["loops"]["inner"]["iterations"]
        ]
    assert ids == [
        occurrence_id(run, "track", frame["nodes"]["track"]) for frame in frames
    ]


def test_interrupted_plugin_occurrence_survives_recovery_without_replay(inbox):
    """Lose the worker after the external write but before it can settle the node."""
    ctx, store, _, handles = inbox
    home = store.root.parent
    writes = []

    class WorkerLost(BaseException):
        pass

    def track(data, origin):
        writes.append(origin)
        raise WorkerLost

    handles[2].dispose()
    handles[2] = ctx.register_workflow_block(
        "track", kind="action", title="Track", handler=track
    )
    store.save(loop_graph(nested=False))
    run = deliver_items(ctx)
    with pytest.raises(WorkerLost):
        runner.advance(home, run)
    checkpoint = Store(home).read(run)
    assert checkpoint["nodes"]["track"]["status"] == "running"
    runner.advance(home, run)
    assert deliver_items(ctx) == run
    runner.advance(home, run)
    recovered = Store(home).read(run)
    assert recovered["status"] == recovered["nodes"]["track"]["status"] == "interrupted"
    assert len(writes) == 1
    for state in (checkpoint, recovered):
        assert writes[0]["occurrence_id"] == occurrence_id(
            run, "track", state["nodes"]["track"]
        )


def test_condition_false_and_untrusted_payload_cannot_change_origin(inbox):
    ctx, store, calls, _ = inbox
    run = send(ctx, "Other")
    runner.advance(store.root.parent, run)
    assert store.read(run)["nodes"]["track"]["status"] == "skipped"
    assert calls == []
    state = store.admit_test(
        "inbox",
        None,
        {"subject": "Shipped", "source": "plugin_trigger:mail:new:1:inbox"},
        None,
        {},
    )
    runner.advance(store.root.parent, state["id"])
    assert calls[0][2]["source"] == "test"
    assert calls[0][2]["test"]


def test_removed_plugin_preserves_document_and_rejects_new_events(inbox):
    ctx, store, _, handles = inbox
    handles[2].dispose()
    with pytest.raises(ValueError, match="Unavailable"):
        send(ctx)
    assert store.history("inbox") == []
    assert store.definition("inbox") == graph()
    handles[0].dispose()
    with pytest.raises(ValueError, match="Unavailable"):
        send(ctx)


def test_profile_and_trigger_ownership(inbox, tmp_path, monkeypatch):
    ctx, store, _, _ = inbox
    with bind_profile_scope(tmp_path / "other", hydrate_secrets=False):
        manager = get_plugin_manager()
        monkeypatch.setattr(manager, "_discovered", True)
        assert not any(b["block"] == "mail:new" for b in workflow_blocks())
        run = send(ctx)
    assert store.read(run)["workflow"] == "inbox"
    with pytest.raises(ValueError, match="matching plugin"):
        store.admit("inbox", {}, "plugin_trigger:other:new:1:inbox", "other")
    with pytest.raises(ValueError, match="matching plugin"):
        store.admit("inbox", {}, "plugin_trigger:mail:new:2:inbox", "old")
    with pytest.raises(ValueError, match="required"):
        send(ctx, delivery="")
    with pytest.raises(ValueError, match="subject"):
        send(ctx, subject=42)


def test_reject_invalid_registration_and_graph(inbox):
    ctx, _, _, _ = inbox
    with pytest.raises(ValueError, match="icon"):
        ctx.register_workflow_block(
            "bad", title="Bad", kind="trigger", icon="https://example.org/icon.svg"
        )
    with pytest.raises(ValueError, match="Duplicate"):
        ctx.register_workflow_block("new", title="Duplicate", kind="trigger")
    with pytest.raises(ValueError, match="handler"):
        ctx.register_workflow_block("other", title="Incomplete", kind="action")
    doc = graph()
    doc["scenario"]["steps"][0]["config"]["version"] = True
    with pytest.raises(ValueError, match="version"):
        parse(doc)
    with pytest.raises(ValueError, match="Unavailable"):
        ctx.workflow_targets("new", version=True)
    doc = graph()
    steps = doc["scenario"]["steps"]
    steps.append({**steps[0], "id": "other"})
    with pytest.raises(ValueError, match="unique"):
        parse(doc)


def test_plugin_catalog_and_editor_follow_host_access(inbox, monkeypatch):
    from fastapi.testclient import TestClient
    from hermes_cli import web_server

    client = TestClient(web_server.app, base_url="http://127.0.0.1")
    monkeypatch.setattr(web_server.app.state, "ui_surface", "dashboard", raising=False)
    monkeypatch.setattr(
        web_server.app.state, "dashboard_workflows", True, raising=False
    )
    assert client.get("/api/workflows/blocks").status_code == 401
    client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    items = client.get("/api/workflows/blocks").json()
    assert any(item["block"] == "mail:new" for item in items)
    assert client.put("/api/workflows", json=graph("another")).status_code == 200
    monkeypatch.setattr(web_server.app.state, "dashboard_workflows", False)
    assert client.put("/api/workflows", json=graph("blocked")).status_code == 403


def test_invalid_action_output_and_nonboolean_condition_fail_the_run(inbox):
    ctx, store, calls, handles = inbox
    for index, key, kind, output, fields in [
        (2, "track", "action", {"tracked": 1}, {"tracked": "boolean"}),
        (1, "shipping", "condition", "true", {}),
    ]:
        handles[index].dispose()
        handles[index] = ctx.register_workflow_block(
            key,
            title=key,
            kind=kind,
            handler=lambda data, origin, value=output: value,
            fields=fields,
        )
        run = send(ctx, delivery=key)
        runner.advance(store.root.parent, run)
        state = store.read(run)
        assert state["status"] == "failed" and "boolean" in state["nodes"][key]["error"]
    assert calls == []
