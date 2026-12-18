"""Swarm ownership contracts and addressed blackboard posts."""

import json
from pathlib import Path

import pytest

from hermes_cli import kanban as kc
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli.kanban_swarm import SwarmWorkerSpec, create_swarm, latest_blackboard
from hermes_cli.swarm_board import posts, replay


@pytest.fixture
def conn(tmp_path):
    c = kbc.connect(tmp_path / "kanban.db")
    yield c
    c.close()


def _swarm(conn, workers, **kw):
    return create_swarm(
        conn, goal="Ship the reports export", workers=workers,
        verifier_assignee="reviewer", synthesizer_assignee="writer", created_by="lead", **kw,
    )


def test_nested_write_claims_block_launch_but_reads_serial_and_shared_writes_pass(conn):
    clash = [
        SwarmWorkerSpec(profile="a", title="Schema", body="", owns=("src/gen",)),
        SwarmWorkerSpec(profile="b", title="Client", body="", owns=("./src/gen/client.py",)),
    ]
    with pytest.raises(ValueError, match="Schema and Client: src/gen overlaps src/gen/client.py"):
        _swarm(conn, clash)
    assert kb.list_tasks(conn) == []

    allowed = [
        SwarmWorkerSpec(profile="a", title="Schema", body="", owns=("src/gen",), reads=("docs",)),
        SwarmWorkerSpec(profile="b", title="Client", body="", owns=("src/gen/client.py",),
                        reads=("src/gen",), after=("Schema",)),
        SwarmWorkerSpec(profile="c", title="Docs", body="", owns=("docs", "CHANGELOG.md"),
                        done_when="docs build"),
        SwarmWorkerSpec(profile="d", title="Notes", body="", owns=("CHANGELOG.md",)),
    ]
    created = _swarm(conn, allowed, shared_writes=["CHANGELOG.md"])
    schema, client, docs, _notes = created.worker_ids
    assert set(kb.parent_ids(conn, client)) == {created.root_id, schema}
    scope = latest_blackboard(conn, created.root_id)["scope_map"]
    docs_row = next(w for w in scope["workers"] if w["task_id"] == docs)
    assert docs_row["owns"] == ["CHANGELOG.md", "docs"]
    assert "src/gen/client.py" in docs_row["must_not_write"]
    assert scope["shared_writes"] == ["CHANGELOG.md"]
    assert "not enforced by the operating system" in kb.get_task(conn, docs).body


def test_group_post_replay_wakes_each_waiting_member_once_and_nobody_else(conn):
    created = _swarm(conn, [
        SwarmWorkerSpec(profile="a", title="UI", body="", group="front"),
        SwarmWorkerSpec(profile="b", title="CSS", body="", group="front"),
        SwarmWorkerSpec(profile="c", title="API", body=""),
        SwarmWorkerSpec(profile="d", title="Old", body="", group="front"),
    ])
    root = created.root_id
    ui, css, api, old = created.worker_ids
    for tid in (ui, css, api):
        assert posts.wait_for_posts(conn, root, tid, author="w") == "waiting"
    kb.complete_task(conn, old, result="done")

    quoted = posts.post_message(conn, root, author="api", to=[api], text="diff: + ping @front @all")
    assert quoted.woken == (api,)
    assert kb.get_task(conn, ui).status == "scheduled"

    first = posts.post_message(conn, root, author="lead", to=["@front"], text="tokens moved", post_id="p1")
    replay = posts.post_message(conn, root, author="lead", to=["@front"], text="tokens moved", post_id="p1")
    assert set(first.woken) == {ui, css}
    assert replay.duplicate and replay.woken == ()
    assert kb.get_task(conn, old).status == "done"
    for tid in (ui, css):
        assert kb.get_task(conn, tid).status == "ready"
        assert [p.post_id for p in posts.inbox(conn, root, tid)] == ["p1"]
    assert posts.inbox(conn, root, api)[0].seq == 1

    posts.ack(conn, root, ui, seq=first.post.seq, author="ui")
    assert posts.inbox(conn, root, ui) == []
    with pytest.raises(ValueError, match="unknown swarm group"):
        posts.post_message(conn, root, author="lead", to=["@nobody"], text="x")



def test_replay_to_a_chosen_post_hides_later_posts_dedupes_deliveries_and_stays_on_its_board(tmp_path, conn):
    created = _swarm(conn, [SwarmWorkerSpec(profile=p, title=p.upper(), body="") for p in "abcd"])
    root = created.root_id
    a, b, c, d = created.worker_ids
    posts.post_message(conn, root, author="a", to=[b, c], text="schema is v2", kind="question", post_id="q1")
    answer = posts.post_message(conn, root, author="b", to=[a], text="v2 confirmed", kind="answer", post_id="a1")
    posts.post_message(conn, root, author="c", to=["@workers"], text="tokens moved", post_id="n1")
    posts.post_message(conn, root, author="b", to=[a], text="correction: v3", kind="answer", post_id="fix")
    # A second delivery of the same post (same id) lands as its own comment.
    dup = json.dumps({"seq": 2, "post_id": "a1", "kind": "answer", "text": "v2 confirmed",
                      "recipients": [a], "to": [a]})
    kb.add_comment(conn, root, author="b", body=posts.POST_PREFIX + dup)
    # A post addressed only to another board's card is not part of this swarm.
    alien = json.dumps({"seq": 9, "post_id": "x", "kind": "note", "text": "elsewhere",
                        "recipients": ["t_other"], "to": ["t_other"]})
    kb.add_comment(conn, root, author="z", body=posts.POST_PREFIX + alien)

    view = replay.replay(conn, root, until="n1")
    assert [p.post_id for p in view.posts] == ["q1", "a1", "n1"]
    assert "correction: v3" not in replay.render(view)
    assert view.posts[1].comment_id == answer.post.comment_id
    assert (view.duplicates_ignored, view.foreign_ignored) == (1, 1)
    edges = {(s, r): n for s, r, n in view.edges}
    assert edges[("b", a)] == 1 and edges[("a", b)] == 1 and edges[("c", d)] == 1
    assert "z" not in {s for s, _r, _n in view.edges}
    assert (root, a) not in view.blockers and (a, created.verifier_id) in view.blockers
    assert replay.replay(conn, root, until="#4").posts[-1].text == "correction: v3"

    other = kbc.connect(tmp_path / "other.db")
    try:
        with pytest.raises(ValueError, match="not a card on this board"):
            replay.replay(other, root)
    finally:
        other.close()


def _plan_file(tmp_path, **overrides):
    plan = {
        "goal": "Ship a CSV export for the reports page",
        "acceptance": "pytest tests/test_export.py passes",
        "workers": [
            {"profile": "backend", "title": "Export endpoint", "owns": ["src/export"]},
            {"profile": "frontend", "title": "Export button", "owns": ["web/export"], "reads": ["src/export"]},
        ],
        "verifier": None,
        "synthesizer": "default",
        **overrides,
    }
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    return path


def test_outcome_plan_previews_missing_reviewer_creates_nothing_and_retry_is_idempotent(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    for name in ("backend", "frontend", "reviewer"):
        (home / "profiles" / name).mkdir(parents=True)
        (home / "profiles" / name / "config.yaml").write_text("model: {}\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    path = _plan_file(tmp_path)

    missing = kc.run_slash(f"swarm --plan {path}")
    assert "verifier: MISSING" in missing
    assert "Missing reviewer" in missing
    ready = kc.run_slash(f"swarm --plan {path} --verifier reviewer")
    assert "Ready to dispatch." in ready and "7 cards" not in ready and "5 cards" in ready
    assert "Nothing was created" in ready
    with kbc.connect_closing() as conn:
        assert kb.list_tasks(conn) == []

    first = json.loads(kc.run_slash(f"swarm --plan {path} --verifier reviewer --yes --json"))
    retry = json.loads(kc.run_slash(f"swarm --plan {path} --yes --json"))
    assert retry == first
    with kbc.connect_closing() as conn:
        assert len(kb.list_tasks(conn)) == 5
        verifier = kb.get_task(conn, first["verifier_id"])
    assert verifier is not None and "pytest tests/test_export.py passes" in (verifier.body or "")
