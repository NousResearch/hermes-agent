"""Relative kanban artifact paths resolve against the task workspace, not cwd (Regression for #176336)."""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_workspace as kbw


@pytest.fixture
def conn(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    with kbc.connect_closing() as c:
        yield c


def test_relative_scratch_artifacts_resolve_against_workspace_not_cwd(
    conn, tmp_path, monkeypatch,
):
    """Relative artifact paths in scratch completions and review handoffs
    resolve against the task workspace rather than the caller's cwd, deduplicate
    overlapping relative/prose spellings, ignore malformed/traversal paths, and
    preserve distinct same-basename files."""
    other_cwd = tmp_path / "gateway-cwd"
    (other_cwd / "out").mkdir(parents=True)
    (other_cwd / "out" / "report.md").write_bytes(b"cwd-decoy")
    monkeypatch.chdir(other_cwd)

    t1 = kb.create_task(conn, title="relative complete")
    ws1 = kbw.resolve_workspace(kb.get_task(conn, t1))
    kbw.set_workspace_path(conn, t1, ws1)
    (ws1 / "out").mkdir(parents=True)
    (ws1 / "alt").mkdir(parents=True)
    (ws1 / "~").mkdir(parents=True)
    ws1_report = ws1 / "out" / "report.md"
    ws1_report.write_bytes(b"workspace-report")
    (ws1 / "alt" / "report.md").write_bytes(b"alt-report")
    (ws1 / "~" / "tilde.txt").write_bytes(b"workspace-tilde")
    (ws1.parent / "outside.txt").write_bytes(b"outside-secret")

    assert kb.complete_task(
        conn, t1, result=f"wrote {ws1_report}",
        metadata={
            "artifacts": [
                "out/report.md",
                "./out/report.md",
                "alt/report.md",
                "./~/tilde.txt",
                "../outside.txt",
                "bad\x00path",
            ],
        },
    )
    completed = [e for e in kb.list_events(conn, t1) if e.kind == "completed"][-1]
    staged1 = [Path(p) for p in completed.payload["artifacts"][:3]]
    attachments1 = kb.list_attachments(conn, t1)

    assert not ws1.exists()
    assert [p.parent for p in staged1] == [kb.task_attachments_dir(t1)] * 3
    assert [p.read_bytes() for p in staged1] == [
        b"workspace-report", b"alt-report", b"workspace-tilde",
    ]
    assert completed.payload["artifacts"][3:] == ["../outside.txt", "bad\x00path"]
    assert [(a.filename, a.stored_path) for a in attachments1] == [
        ("report.md", str(staged1[0].resolve())),
        ("report_1.md", str(staged1[1].resolve())),
        ("tilde.txt", str(staged1[2].resolve())),
    ]

    t2 = kb.create_task(conn, title="relative review")
    ws2 = kbw.resolve_workspace(kb.get_task(conn, t2))
    kbw.set_workspace_path(conn, t2, ws2)
    (ws2 / "out").mkdir(parents=True)
    (ws2 / "out" / "evidence.json").write_bytes(b'{"ok": true}')
    kb.claim_task(conn, t2)
    run_id = kb.get_task(conn, t2).current_run_id
    assert run_id is not None

    with pytest.raises(kb.ArtifactPreservationError):
        kb.request_review(
            conn, t2, summary="missing",
            metadata={"artifacts": ["out/evidence.json", "out/missing.json"]},
            expected_run_id=run_id,
        )
    assert kb.get_task(conn, t2).status == "running"
    assert ws2.exists()
    att_dir2 = kb.task_attachments_dir(t2)
    assert not att_dir2.exists() or not any(att_dir2.iterdir())

    assert kb.request_review(
        conn, t2, summary=f"ready: {ws2 / 'out' / 'evidence.json'}",
        metadata={"artifacts": ["out/evidence.json"]}, expected_run_id=run_id,
    )
    handoff = [e for e in kb.list_events(conn, t2) if e.kind == "review_requested"][-1]
    persisted2 = Path(handoff.payload["artifacts"][0])
    assert len(handoff.payload["artifacts"]) == 1
    assert kb.complete_task(conn, t2, summary="approved")
    attachments2 = kb.list_attachments(conn, t2)

    assert not ws2.exists()
    assert persisted2.parent == att_dir2
    assert persisted2.read_bytes() == b'{"ok": true}'
    assert [(a.filename, a.stored_path) for a in attachments2] == [
        ("evidence.json", str(persisted2.resolve()))
    ]
