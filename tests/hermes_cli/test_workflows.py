"""Exercise saved graph runs and profile-scoped entry points."""

from itertools import pairwise
import json
from pathlib import Path
import subprocess
import sys
import time

import pytest
from starlette.testclient import TestClient

from hermes_cli.workflows.graph import parse
from hermes_cli.workflows.runner import advance, recover, start
from hermes_cli.workflows.store import Conflict, Store
from hermes_constants import get_hermes_home
from hermes_platform.resolver import locate_command


def step(key, kind, **config):
    return {"id": key, "kind": kind, "config": config}


def edge(source, target, port="out"):
    return {"source": source, "target": target, "sourceHandle": port}


def document(steps, edges):
    return {
        "id": "workflow",
        "name": "Workflow",
        "scenario": {
            "version": 1,
            "steps": [step("trigger", "trigger"), *steps],
            "edges": edges,
        },
    }


def wait_for(store, run_id, predicate, timeout=12):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        run = store.read(run_id)
        if predicate(run):
            return run
        time.sleep(0.05)
    pytest.fail(f"Run never reached the expected state: {store.read(run_id)}")


@pytest.mark.parametrize("inline", [False, True], ids=["file", "editor"])
@pytest.mark.parametrize(
    "suffix,body",
    [
        (
            "py",
            "import json,sys\nprint(json.dumps({'type': json.load(sys.stdin)['payload']['type'].lower()}))\n",
        ),
        (
            "cjs",
            "const data = JSON.parse(require('node:fs').readFileSync(0,'utf8'));\n"
            "console.log(JSON.stringify({type:data.payload.type.toLowerCase()}));\n",
        ),
    ],
)
def test_script_switch_join_and_approval_checkpoint(
    tmp_path, monkeypatch, suffix, body, inline
):
    if suffix == "cjs" and not locate_command("node").found:
        pytest.skip("JavaScript execution requires Node.js")
    store = Store(tmp_path)
    scripts = store.root / "scripts"
    if inline:
        config = {
            "language": "python" if suffix == "py" else "javascript",
            "source": body,
        }
    else:
        scripts.mkdir(parents=True)
        (scripts / f"normalize.{suffix}").write_text(body, encoding="utf-8")
        config = {"file": f"normalize.{suffix}"}
    approvals = [
        step("review", "approval", message="Confirm deployment?"),
        step("wrong", "approval", message="Wrong branch"),
        step("join", "agent", profile="career", prompt="Summarize inputs"),
    ]
    calls = []

    def agent(home, config, data, identity, cancelled, checkpoint):
        calls.append((home, config["profile"], config["prompt"], data))
        checkpoint(session_id="sample-session", profile="career")
        return {"result": "ok"}

    monkeypatch.setattr("hermes_cli.workflows.steps.agent", agent)
    check = {
        "id": "career",
        "path": "inputs.normalize.type",
        "op": "eq",
        "value": "career",
    }
    store.save(
        document(
            [
                step("normalize", "script", **config),
                step("choose", "switch", cases=[check]),
                *approvals,
            ],
            [
                edge("trigger", "normalize"),
                edge("normalize", "choose"),
                edge("choose", "review", "career"),
                edge("choose", "wrong", "default"),
                edge("review", "join", "approved"),
                edge("wrong", "join", "approved"),
            ],
        )
    )
    run, _created = store.admit("workflow", {"type": "CAREER"}, "manual")
    run_id = run["id"]
    advance(tmp_path, run_id)
    waiting = Store(tmp_path).read(run_id)
    assert waiting["status"] == "waiting" and not calls
    assert waiting["nodes"]["wrong"]["status"] == "skipped"
    assert waiting["nodes"]["normalize"]["output"] == {"type": "career"}
    assert not list(scripts.glob(".workflow-*"))

    # Subsequent edits and a new process never change which graph this run will continue.
    store.save(document([], []))
    store.request(run_id, "approve", "review")
    with pytest.raises(Conflict, match="no longer"):
        store.request(run_id, "reject", "review")
    advance(tmp_path, run_id)
    final = store.read(run_id)
    assert final["status"] == "completed"
    assert final["nodes"]["join"]["session_id"] == "sample-session"
    assert [(home, profile, prompt) for home, profile, prompt, _ in calls] == [
        (tmp_path, "career", "Summarize inputs")
    ]
    assert calls[0][-1]["outputs"]["normalize"] == {"type": "career"}


@pytest.mark.parametrize(
    "action,outcome", [("cancel", "cancelled"), ("kill", "interrupted")]
)
def test_active_process_has_one_owner(tmp_path, action, outcome):
    store = Store(tmp_path)
    directory = store.root / "scripts"
    directory.mkdir(parents=True)
    (directory / "write.py").write_text(
        "from pathlib import Path\nimport time\n"
        "with Path('calls').open('a') as log: log.write('start\\n')\n"
        "time.sleep(8)\nprint('{}')\n",
        encoding="utf-8",
    )
    store.save(
        document([step("work", "script", file="write.py")], [edge("trigger", "work")])
    )
    run, _ = store.admit("workflow", {}, "manual")
    repo = Path(__file__).resolve().parents[2]
    child = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from pathlib import Path; import sys\n"
            "from hermes_cli.workflows.runner import advance\n"
            "advance(Path(sys.argv[1]), sys.argv[2])",
            str(tmp_path),
            run["id"],
        ],
        cwd=repo,
    )
    try:
        wait_for(store, run["id"], lambda _: (directory / "calls").exists())
        advance(tmp_path, run["id"])
        assert store.read(run["id"])["nodes"]["work"]["status"] == "running"
        if action == "kill":
            child.kill()
            child.wait(timeout=5)
            advance(tmp_path, run["id"])
        else:
            store.request(run["id"], action)
            child.wait(timeout=5)
        final = store.read(run["id"])
        assert final["status"] == outcome
        assert "execution_outcome" not in final["nodes"]["work"]
        assert (directory / "calls").read_text().splitlines() == ["start"]
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)


@pytest.mark.parametrize("settlement", ["completed", "cancelled", "interrupted"])
def test_agent_settlement_preserves_known_completion_on_cancel(
    tmp_path, monkeypatch, settlement
):
    from hermes_cli.workflows.steps import StepInterrupted

    store = Store(tmp_path)
    store.save(
        document(
            [
                step("first", "agent", profile="default", prompt="First"),
                step("successor", "agent", profile="default", prompt="Successor"),
            ],
            [edge("trigger", "first"), edge("first", "successor")],
        )
    )
    run, _ = store.admit("workflow", {}, "manual")
    calls = []

    def agent(home, config, data, identity, cancelled, checkpoint):
        calls.append(config["prompt"])
        if config["prompt"] == "First":
            checkpoint(
                session_id="first-session",
                profile="default",
                admission="first-admission",
            )
            if settlement != "completed":
                store.request(run["id"], "cancel")
            if settlement == "interrupted":
                raise StepInterrupted("The terminal receipt is unknown")
        return {"response": "agent result"}

    monkeypatch.setattr("hermes_cli.workflows.steps.agent", agent)
    assert advance(tmp_path, run["id"])
    final = Store(tmp_path).read(run["id"])
    assert final["status"] == settlement
    assert final["control"] is None
    node = final["nodes"]["first"]
    assert (node["session_id"], node["profile"], node["admission"]) == (
        "first-session",
        "default",
        "first-admission",
    )
    assert node.get("execution_outcome") == (
        "completed_before_settlement" if settlement == "cancelled" else None
    )
    if settlement == "completed":
        assert node["status"] == "done"
        assert node["output"] == {"response": "agent result"}
        assert calls == ["First", "Successor"]
    else:
        assert node["status"] == settlement
        assert "output" not in node and "port" not in node
        assert "successor" not in final["nodes"]
        assert calls == ["First"]


def test_dashboard_save_run_schedule_and_owner_scope(tmp_path):
    from hermes_cli import web_server
    from cron.scheduler import run_job

    client = TestClient(web_server.app)
    assert client.get("/api/workflows").status_code == 401
    client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    name = get_hermes_home()
    default = Store(name)
    graph = document([step("wait", "wait", seconds=1)], [edge("trigger", "wait")])
    saved = client.put("/api/workflows", json=graph)
    assert saved.status_code == 200, saved.text
    assert client.get("/api/workflows?profile=does-not-exist").status_code == 404
    submitted = client.post(
        "/api/workflows/workflow/runs", json={"payload": {"manual": True}}
    )
    assert submitted.status_code == 202, submitted.text
    run_id = submitted.json()["id"]
    wait_for(default, run_id, lambda run: run["status"] == "waiting")
    paused = client.post(
        f"/api/workflows/runs/{run_id}/control", json={"action": "pause"}
    )
    assert paused.json()["status"] == "paused"
    resumed = client.post(
        f"/api/workflows/runs/{run_id}/control", json={"action": "resume"}
    )
    assert resumed.status_code == 200
    wait_for(
        default,
        run_id,
        lambda run: run["wake"] is not None and run["wake"] <= time.time(),
    )
    recover()
    wait_for(default, run_id, lambda run: run["status"] == "completed")
    assert client.get(f"/api/workflows/runs/{run_id}").json()["payload"] == {
        "manual": True
    }

    scheduled = client.post(
        "/api/workflows/workflow/schedule", json={"schedule": "0 9 * * *"}
    )
    assert scheduled.status_code == 201, scheduled.text
    job = scheduled.json()
    assert job["no_agent"] is True
    cron = client.get("/api/cron/jobs?profile=default")
    assert cron.status_code == 200, cron.text
    assert (
        next(row for row in cron.json() if row["id"] == job["id"])["workflow_target"][
            "id"
        ]
        == "workflow"
    )
    ok, _, out, error = run_job(job)
    assert ok, error
    queued = default.read(json.loads(out)["run_id"])
    assert queued["source"] == "schedule"
    assert queued["status"] == "queued"


def test_dashboard_lists_gateway_webhook_target_without_credentials():
    from hermes_cli import web_server
    from hermes_cli.config import atomic_config_write

    route = {
        "signature": "github",
        "secret": "fixture-webhook-secret",
        "profile": "research",
        "workflow": "intake",
        "prompt": "fixture-private-template",
    }
    atomic_config_write(
        get_hermes_home() / "config.yaml",
        {
            "platforms": {
                "webhook": {
                    "enabled": True,
                    "extra": {"routes": {"review-request": route}},
                }
            }
        },
    )
    client = TestClient(
        web_server.app,
        headers={web_server._SESSION_HEADER_NAME: web_server._SESSION_TOKEN},
    )
    response = client.get("/api/webhooks?profile=default")
    assert response.status_code == 200, response.text
    (target,) = response.json()["subscriptions"]
    assert (
        target["name"],
        target["workflow"],
        target["profile"],
        target["source"],
    ) == (
        "review-request",
        "intake",
        "research",
        "gateway",
    )
    assert target["url"].endswith("/p/research/webhooks/review-request")
    assert "fixture-webhook-secret" not in response.text
    assert "fixture-private-template" not in response.text


def test_graph_rejects_disconnected_cycle_and_invalid_port():
    items = [step("one", "wait", seconds=1), step("two", "wait", seconds=1)]
    with pytest.raises(ValueError, match="acyclic"):
        parse(document(items, [edge("one", "two"), edge("two", "one")]))
    with pytest.raises(ValueError, match="Invalid or duplicate connection"):
        parse(document(items, [edge("trigger", "one", "typo")]))


def test_graph_accepts_nodes_above_and_left_of_the_origin():
    graph = document([], [])
    trigger = graph["scenario"]["steps"][0]
    trigger["position"] = {"x": -240, "y": -80}
    assert parse(graph).steps["trigger"]["position"] == {"x": -240, "y": -80}
    trigger["position"]["x"] = -10001
    with pytest.raises(ValueError, match="Invalid position"):
        parse(graph)


def test_script_editor_requires_host_access_and_imports_only_saved_references(
    monkeypatch,
):
    from hermes_cli import web_server

    client = TestClient(web_server.app, base_url="http://127.0.0.1")
    client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    store = Store(get_hermes_home())
    scripts = store.root / "scripts"
    scripts.mkdir(parents=True)
    original = scripts / "normalize.py"
    original.write_text("print('null')\n", encoding="utf-8")
    connections = [edge("trigger", "normalize")]
    legacy = document([step("normalize", "script", file="normalize.py")], connections)
    inline = document(
        [step("normalize", "script", language="python", source="print('42')")],
        connections,
    )
    source_url = "/api/workflows/workflow/scripts/normalize"

    monkeypatch.setattr(web_server.app.state, "ui_surface", "dashboard", raising=False)
    assert client.put("/api/workflows", json=legacy).status_code == 200
    assert client.put("/api/workflows", json=inline).status_code == 403
    assert client.get(source_url).status_code == 403

    monkeypatch.setattr(
        web_server.app.state, "dashboard_workflows", True, raising=False
    )
    anonymous = TestClient(web_server.app, base_url="http://127.0.0.1")
    assert anonymous.put("/api/workflows", json=inline).status_code == 401
    assert client.put("/api/workflows", json=inline).status_code == 200
    assert client.put("/api/workflows", json=legacy).status_code == 200
    monkeypatch.setattr(web_server.app.state, "ui_surface", "webapp")
    monkeypatch.setattr(web_server.app.state, "bound_host", "127.0.0.1", raising=False)
    response = client.get(source_url)
    assert response.json() == {"language": "python", "source": "print('null')\n"}
    assert client.get("/api/workflows/workflow/scripts/trigger").status_code == 404
    original.unlink()
    assert client.get(source_url).status_code == 404

    saved = client.put("/api/workflows", json=inline)
    assert saved.status_code == 200, saved.text
    assert client.get(source_url).status_code == 404
    submitted = client.post("/api/workflows/workflow/runs", json={"payload": {}})
    assert submitted.status_code == 202, submitted.text
    result = wait_for(
        store, submitted.json()["id"], lambda row: row["status"] == "completed"
    )
    assert result["nodes"]["normalize"]["output"] == 42
    assert not list(scripts.glob(".workflow-*"))


def test_editor_test_snapshots_unsaved_code_pins_outputs_and_stops_at_selected_step(
    monkeypatch,
):
    from hermes_cli import web_server

    client = TestClient(web_server.app, base_url="http://127.0.0.1")
    client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    store = Store(get_hermes_home())
    route = "/api/workflows/workflow/test-runs"
    saved = document(
        [step("normalize", "script", language="python", source="print('42')")],
        [edge("trigger", "normalize")],
    )
    store.save(saved)
    forbidden_code = {
        "language": "python",
        "source": "raise RuntimeError('This step should not run')",
    }
    draft = document(
        [
            step("normalize", "script", **forbidden_code),
            step("branch", "if", path="inputs.normalize.ready", op="eq", value=True),
            step(
                "chosen",
                "script",
                language="python",
                source=(
                    "import json, sys\n"
                    "print(json.dumps(json.load(sys.stdin)['outputs']['normalize']))\n"
                ),
            ),
            step("other", "script", **forbidden_code),
            step("after", "script", **forbidden_code),
            step("sibling", "script", **forbidden_code),
        ],
        [
            edge("trigger", "sibling"),
            edge("trigger", "normalize"),
            edge("normalize", "branch"),
            edge("branch", "chosen", "true"),
            edge("branch", "other", "false"),
            edge("chosen", "after"),
        ],
    )
    body = {
        "document": draft,
        "through": "chosen",
        "payload": {"job": "example"},
        "pins": {"normalize": {"port": "out", "output": {"ready": True}}},
    }

    monkeypatch.setattr(web_server.app.state, "ui_surface", "dashboard", raising=False)
    assert client.post(route, json=body).status_code == 403
    saved_test = client.post(route, json={"through": "normalize"})
    assert saved_test.status_code == 202
    monkeypatch.setattr(web_server.app.state, "ui_surface", "webapp")
    monkeypatch.setattr(web_server.app.state, "bound_host", "127.0.0.1", raising=False)
    assert client.post(route, json={**body, "through": "missing"}).status_code == 422
    assert (
        client.post(
            route, json={**body, "pins": {"branch": {"port": "out", "output": None}}}
        ).status_code
        == 422
    )
    submitted = client.post(route, json=body)
    assert submitted.status_code == 202, submitted.text
    result = wait_for(
        store, submitted.json()["id"], lambda row: row["status"] == "completed"
    )
    assert result["source"] == "test" and result["test"] == {
        "through": "chosen",
        "pins": body["pins"],
    }
    assert result["definition"] == draft
    assert result["nodes"]["normalize"]["pinned"] is True
    assert result["nodes"]["branch"]["port"] == "true"
    assert result["nodes"]["chosen"]["parents"] == ["branch"]
    assert result["nodes"]["chosen"]["output"] == {"ready": True}
    assert all(
        result["nodes"][node]["status"] == "excluded"
        for node in ("after", "other", "sibling")
    )
    assert store.definition("workflow") == saved

    unpinned = client.post(route, json={**body, "pins": {}})
    failed = wait_for(
        store, unpinned.json()["id"], lambda row: row["status"] == "failed"
    )
    assert "This step should not run" in failed["nodes"]["normalize"]["error"]
    completed_saved = wait_for(
        store, saved_test.json()["id"], lambda row: row["status"] == "completed"
    )
    assert completed_saved["nodes"]["normalize"]["output"] == 42


def test_full_editor_test_can_mock_approval_and_a_wait_without_affecting_schedules(
    tmp_path,
):
    store = Store(tmp_path)
    graph = document(
        [
            step("review", "approval", message="Review?"),
            step("wait", "wait", seconds=3600),
        ],
        [edge("trigger", "review"), edge("review", "wait", "approved")],
    )
    store.save(graph)
    pins = {
        "review": {"port": "approved", "output": None},
        "wait": {"port": "out", "output": None},
    }
    test_run = store.admit_test("workflow", None, {}, None, pins)
    advance(tmp_path, test_run["id"])
    result = store.read(test_run["id"])
    assert result["status"] == "completed"
    assert result["nodes"]["review"]["port"] == "approved"
    assert result["nodes"]["wait"]["pinned"] is True
    schedule, _ = store.admit("workflow", {}, "schedule")
    advance(tmp_path, schedule["id"])
    actual = store.read(schedule["id"])
    assert actual["status"] == "waiting"
    assert actual["nodes"]["review"]["status"] == "approval"
    assert "wait" not in actual["nodes"]


def test_schedule_node_applies_one_job_and_starts_its_own_branch():
    """An updated schedule changes its job rather than redirecting a different entry."""
    from cron.scheduler import run_job
    from hermes_cli import web_server

    client = TestClient(
        web_server.app,
        headers={web_server._SESSION_HEADER_NAME: web_server._SESSION_TOKEN},
    )
    store = Store(get_hermes_home())
    scheduled = step("daily", "schedule", schedule="0 9 * * *")
    webhook = step("incoming", "webhook", route="jobs")
    node = step("review", "approval", message="Review the intake?")
    graph = document([scheduled, webhook, node], [edge("daily", "review")])
    assert client.put("/api/workflows", json=graph).status_code == 200

    url = "/api/workflows/workflow/schedule/daily"
    assert client.get(url).json() is None
    response = client.put(url)
    assert response.status_code == 200, response.text
    first = response.json()
    assert client.put(url).json()["id"] == first["id"]
    scheduled["config"]["schedule"] = "0 10 * * *"
    assert client.put("/api/workflows", json=graph).status_code == 200
    updated = client.put(url).json()
    assert updated["id"] == first["id"]
    assert updated["schedule_display"] == "0 10 * * *"

    ok, _, output, failure = run_job(updated)
    assert ok, failure
    run_id = json.loads(output)["run_id"]
    advance(get_hermes_home(), run_id)
    run = store.read(run_id)
    assert run["trigger"] == "daily"
    assert run["nodes"]["daily"]["output"] is None
    assert run["nodes"]["incoming"]["status"] == "skipped"
    assert run["nodes"]["trigger"]["status"] == "skipped"
    assert run["nodes"]["review"]["status"] == "approval"
    legacy, _ = store.admit("workflow", None, "schedule")
    assert legacy["trigger"] == "trigger"


def loop_document(*body, max_items=100):
    """Build a manual loop with a completion step and a linear body."""
    steps = [
        step("each", "loop", path="payload.items", max_items=max_items),
        *body,
        step(
            "summary",
            "script",
            language="python",
            source="import json,sys\nprint(json.dumps(json.load(sys.stdin)['inputs']['each']))",
        ),
    ]
    edges = [
        edge("trigger", "each"),
        edge("each", body[0]["id"], "item"),
        edge("each", "summary", "done"),
    ]
    edges.extend(edge(left["id"], right["id"]) for left, right in pairwise(body))
    return document(steps, edges)


def test_loop_runs_inline_script_for_each_item_in_order(tmp_path):
    store = Store(tmp_path)
    script = step(
        "transform",
        "script",
        language="python",
        source="import json,sys\nvalue=json.load(sys.stdin)['outputs']['each']\nprint(json.dumps(value['item']*3))",
    )
    graph = loop_document(script)
    store.save(graph)
    run, _ = store.admit(graph["id"], {"items": [4, 2, 5]}, "manual")
    advance(tmp_path, run["id"])
    result = store.read(run["id"])
    assert result["status"] == "completed"
    assert result["nodes"]["summary"]["output"] == {
        "count": 3,
        "results": [
            {"index": 0, "outputs": {"transform": 12}},
            {"index": 1, "outputs": {"transform": 6}},
            {"index": 2, "outputs": {"transform": 15}},
        ],
    }
    assert [
        frame["input"]["item"] for frame in result["loops"]["each"]["iterations"]
    ] == [4, 2, 5]
    assert "items" not in result["loops"]["each"]


@pytest.mark.parametrize("settlement", ["cancelled", "interrupted"])
def test_loop_cancel_preserves_completed_item_and_current_agent_session(
    tmp_path, monkeypatch, settlement
):
    """Distinguish a known completion from an interrupted agent after a loop item is archived."""
    from hermes_cli.workflows.steps import StepInterrupted

    store = Store(tmp_path)
    graph = loop_document(
        step("review", "agent", profile="default", prompt="Review the current item")
    )
    store.save(graph)
    run, _ = store.admit(graph["id"], {"items": ["first", "second", "third"]}, "manual")
    calls = []

    def agent(home, config, data, identity, cancelled, checkpoint):
        item = data["outputs"]["each"]["item"]
        calls.append((item, identity))
        checkpoint(
            session_id=f"{item}-session",
            profile="default",
            admission=f"{item}-admission",
        )
        if item == "second":
            store.request(run["id"], "cancel")
            if settlement == "interrupted":
                raise StepInterrupted("The terminal receipt is unknown")
        return {"response": item}

    monkeypatch.setattr("hermes_cli.workflows.steps.agent", agent)
    assert advance(tmp_path, run["id"])
    reopened = Store(tmp_path)
    assert advance(tmp_path, run["id"])
    result = reopened.read(run["id"])
    assert result["status"] == settlement and result["control"] is None
    assert [item for item, _ in calls] == ["first", "second"]
    assert calls[0][1] != calls[1][1]
    assert "summary" not in result["nodes"]
    (archived,) = result["loops"]["each"]["iterations"]
    assert archived["input"]["index"] == 0
    first = archived["nodes"]["review"]
    assert (first["status"], first["session_id"], first["admission"]) == (
        "done",
        "first-session",
        "first-admission",
    )
    assert first["output"] == {"response": "first"}
    current = result["nodes"]["review"]
    assert (
        current["status"],
        current["iteration"],
        current["session_id"],
        current["profile"],
        current["admission"],
    ) == (
        settlement,
        1,
        "second-session",
        "default",
        "second-admission",
    )
    assert "output" not in current and "port" not in current
    if settlement == "cancelled":
        assert current["execution_outcome"] == "completed_before_settlement"
    else:
        assert "execution_outcome" not in current
        assert current["error"] == "The terminal receipt is unknown"


def test_loop_approval_is_scoped_to_its_iteration_and_survives_restart(tmp_path):
    store = Store(tmp_path)
    graph = loop_document(step("review", "approval", message="Review current item?"))
    store.save(graph)
    run, _ = store.admit(graph["id"], {"items": ["first", "second"]}, "manual")
    key = run["id"]
    advance(tmp_path, key)
    first = store.read(key)
    assert first["status"] == "waiting" and "summary" not in first["nodes"]
    assert first["nodes"]["review"]["iteration"] == 0
    with pytest.raises(Conflict):
        store.request(key, "approve", "review")
    store.request(key, "approve", "review", iteration=0)
    advance(tmp_path, key)
    second = Store(tmp_path).read(key)
    assert second["nodes"]["review"]["iteration"] == 1
    assert (
        second["loops"]["each"]["iterations"][0]["nodes"]["review"]["port"]
        == "approved"
    )
    with pytest.raises(Conflict):
        store.request(key, "approve", "review", iteration=0)
    store.request(key, "reject", "review", iteration=1)
    advance(tmp_path, key)
    final = store.read(key)
    assert final["status"] == "completed"
    assert [
        part["outputs"]["review"]["decision"]
        for part in final["nodes"]["summary"]["output"]["results"]
    ] == [
        "approved",
        "rejected",
    ]


@pytest.mark.parametrize(
    "items,status", [([], "completed"), ([1, 2], "failed"), ({"bad": 1}, "failed")]
)
def test_loop_guards_input_before_any_body_side_effect(tmp_path, items, status):
    store = Store(tmp_path)
    graph = loop_document(
        step("review", "approval", message="Do a thing?"), max_items=1
    )
    store.save(graph)
    run, _ = store.admit(graph["id"], {"items": items}, "manual")
    advance(tmp_path, run["id"])
    result = store.read(run["id"])
    assert result["status"] == status
    if status == "completed":
        assert result["nodes"]["summary"]["output"] == {"count": 0, "results": []}
        assert result["nodes"]["review"]["status"] == "skipped"
    else:
        assert "review" not in result["nodes"] and "summary" not in result["nodes"]


def test_loop_test_through_done_includes_body_and_each_agent_gets_its_own_turn(
    tmp_path, monkeypatch
):
    from hermes_cli.workflows import steps

    keys = []

    def agent(_home, _config, data, identity, _cancelled, _checkpoint):
        keys.append(identity)
        return data["outputs"]["each"]["item"]

    monkeypatch.setattr(steps, "agent", agent)
    graph = loop_document(
        step("agent", "agent", profile="default", prompt="Review this item")
    )
    store = Store(tmp_path)
    run = store.admit_test(graph["id"], graph, {"items": ["x", "y"]}, "summary", {})
    advance(tmp_path, run["id"])
    result = store.read(run["id"])
    assert len(set(keys)) == len(keys) == 2
    assert result["status"] == "completed"
    assert result["nodes"]["summary"]["output"]["results"] == [
        {"index": 0, "outputs": {"agent": "x"}},
        {"index": 1, "outputs": {"agent": "y"}},
    ]


def test_loop_rejects_item_branch_rejoining_done_directly():
    graph = loop_document(step("review", "approval", message="Review?"))
    graph["scenario"]["edges"].append(edge("review", "summary", "approved"))
    with pytest.raises(ValueError, match="item branch"):
        parse(graph)


def test_nested_retry_routes_each_job_and_passes_feedback_without_reusing_agent_turns(
    tmp_path, monkeypatch
):
    """A five-attempt child stops on success and hands its results back to its own job."""
    graph = document(
        [
            step("jobs", "loop", path="payload.jobs"),
            step(
                "retry",
                "loop",
                mode="count",
                max_attempts=5,
                condition={"path": "outputs.score.score", "op": "gt", "value": 90},
            ),
            step(
                "score",
                "agent",
                profile="default",
                prompt="Score the next résumé draft",
            ),
            step("prepared", "script", language="python", source="print('true')"),
            step("exhausted", "script", language="python", source="print('false')"),
            step(
                "summary",
                "script",
                language="python",
                source="import json,sys\nprint(json.dumps(json.load(sys.stdin)['inputs']['jobs']))",
            ),
        ],
        [
            edge("trigger", "jobs"),
            edge("jobs", "retry", "item"),
            edge("retry", "score", "item"),
            edge("retry", "prepared", "success"),
            edge("retry", "exhausted", "exhausted"),
            edge("jobs", "summary", "done"),
        ],
    )
    calls = []

    def agent(_home, _config, data, identity, _cancelled, checkpoint):
        job, attempt = (data["outputs"][name]["item"] for name in ("jobs", "retry"))
        previous = data["outputs"]["retry"].get("previous")
        if attempt == 1:
            assert previous is None
        else:
            assert previous["outputs"]["score"]["feedback"] == f"{job}:{attempt - 1}"
        calls.append((job, attempt, identity))
        checkpoint(session_id=f"{job}-{attempt}", profile="default")
        return {
            "score": 92 if job == "passes" and attempt == 2 else 90,
            "feedback": f"{job}:{attempt}",
        }

    monkeypatch.setattr("hermes_cli.workflows.steps.agent", agent)
    store = Store(tmp_path)
    run = store.admit_test(
        graph["id"], graph, {"jobs": ["passes", "fails"]}, "summary", {}
    )
    assert advance(tmp_path, run["id"])
    state = store.read(run["id"])
    assert state["status"] == "completed"
    assert [(job, attempt) for job, attempt, _ in calls] == [
        ("passes", 1),
        ("passes", 2),
        *(("fails", n) for n in range(1, 6)),
    ]
    assert len({identity for _, _, identity in calls}) == 7
    assert state["nodes"]["summary"]["output"] == {
        "count": 2,
        "results": [
            {"index": 0, "outputs": {"prepared": True}},
            {"index": 1, "outputs": {"exhausted": False}},
        ],
    }
    first, second = state["loops"]["jobs"]["iterations"]
    for frame, port, count in ((first, "success", 2), (second, "exhausted", 5)):
        retry = frame["nodes"]["retry"]
        assert (retry["port"], retry["output"]["count"]) == (port, count)
        assert (
            retry["output"]["last"]["outputs"]["score"]["feedback"]
            == f"{frame['input']['item']}:{count}"
        )
        iterations = frame["loops"]["retry"]["iterations"]
        assert [item["nodes"]["score"]["session_id"] for item in iterations] == [
            f"{frame['input']['item']}-{n}" for n in range(1, count + 1)
        ]


@pytest.mark.parametrize(
    "mode,path,expected,port",
    [
        ("count", None, 3, "done"),
        ("while", "payload.continue", 0, "success"),
        ("while", "outputs.check.more", 2, "success"),
        ("while", "payload.always", 3, "exhausted"),
    ],
)
def test_loop_without_an_input_list(tmp_path, mode, path, expected, port):
    """Cover fixed counts, while entry checks, output-driven while, and the cap."""
    config = {"mode": mode, "max_attempts": 3}
    if path is not None:
        config["condition"] = {"path": path, "op": "eq", "value": True}
    graph = document(
        [
            step("repeat", "loop", **config),
            step(
                "check",
                "script",
                language="python",
                source="import json,sys\nattempt=json.load(sys.stdin)['outputs']['repeat']['item']"
                "\nprint(json.dumps({'more': attempt < 2}))",
            ),
        ],
        [edge("trigger", "repeat"), edge("repeat", "check", "item")],
    )
    store = Store(tmp_path)
    store.save(graph)
    run, _ = store.admit(graph["id"], {"continue": False, "always": True}, "manual")
    assert advance(tmp_path, run["id"])
    state = store.read(run["id"])
    loop = state["nodes"]["repeat"]
    assert state["status"] == "completed"
    assert (loop["port"], loop["output"]["count"]) == (port, expected)
    assert len(loop["output"]["results"]) == expected
    if not expected:
        assert state["nodes"]["check"]["status"] == "skipped"


def test_nested_approval_rejects_a_stale_outer_iteration(tmp_path):
    """The same inner index in a later outer item must have a different approval scope."""
    graph = document(
        [
            step("outer", "loop", path="payload"),
            step("inner", "loop", mode="count", max_attempts=1),
            step("review", "approval", message="Approve this item?"),
        ],
        [
            edge("trigger", "outer"),
            edge("outer", "inner", "item"),
            edge("inner", "review", "item"),
        ],
    )
    store = Store(tmp_path)
    store.save(graph)
    run, _ = store.admit(graph["id"], ["first", "second"], "manual")
    key = run["id"]
    assert advance(tmp_path, key)
    assert store.read(key)["nodes"]["review"]["iteration_path"] == [0, 0]
    store.request(key, "approve", "review", iteration=0, iteration_path=[0, 0])
    assert advance(tmp_path, key)
    assert store.read(key)["nodes"]["review"]["iteration_path"] == [1, 0]
    with pytest.raises(Conflict):
        store.request(key, "approve", "review", iteration=0, iteration_path=[0, 0])
    store.request(key, "reject", "review", iteration=0, iteration_path=[1, 0])
    assert advance(tmp_path, key)
    assert store.read(key)["status"] == "completed"
