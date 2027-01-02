"""Project sources: an approved-file manifest that chats reach only through ``@source:<label>``."""

from __future__ import annotations

import argparse

from hermes_cli import projects_cmd, projects_db as pdb
from agent.context_references import preprocess_context_references


def test_source_reference_reaches_only_manifest_files_and_detach_keeps_the_file(tmp_path):
    folder = tmp_path / "big"
    folder.mkdir()
    for i in range(50):
        (folder / f"file{i:02}.txt").write_text(f"filler {i}\n", encoding="utf-8")
    (folder / "brief.md").write_text("Ship the tracker by Friday.\n", encoding="utf-8")
    (folder / "notes.txt").write_text("Staging is green.\n", encoding="utf-8")
    (folder / "private.txt").write_text("PRIVATE do not share\n", encoding="utf-8")
    with pdb.connect_closing() as conn:
        pid = pdb.create_project(conn, name="Tracker", folders=[str(folder)])
        pdb.add_file_source(conn, pid, str(folder / "brief.md"))
        notes = pdb.add_file_source(conn, pid, str(folder / "notes.txt"))

    def attach(ref: str):
        return preprocess_context_references(f"use {ref}", cwd=str(folder), context_length=100_000)

    assert "Ship the tracker" in attach("@source:brief.md").message
    assert "Staging is green" in attach("@source:notes.txt").message
    for ref in ("@source:private.txt", "@source:../big/private.txt", f"@source:{folder / 'private.txt'}"):
        result = attach(ref)
        assert "PRIVATE" not in result.message
        assert any("not a source" in w for w in result.warnings)

    with pdb.connect_closing() as conn:
        assert pdb.detach_source(conn, pid, notes.id)
    assert (folder / "notes.txt").read_text() == "Staging is green.\n"
    assert "Staging is green" not in attach("@source:notes.txt").message

    (folder / "brief.md").unlink()
    gone = attach("@source:brief.md")
    assert "Ship the tracker" not in gone.message
    assert any("missing" in w for w in gone.warnings)


def test_save_reply_keeps_only_the_final_answer_with_its_origin(tmp_path, capsys):
    from hermes_state import SessionDB

    db = SessionDB()
    sid = "20261214_save_reply"
    db.create_session(sid, "cli")
    db.append_message(sid, "user", "What did the build log say?")
    db.append_message(sid, "assistant", "", tool_calls=[{"id": "c1", "type": "function", "function": {
        "name": "terminal", "arguments": '{"command": "cat build.log"}'}}])
    db.append_message(sid, "tool", "TOOL-PAYLOAD 412 lines", tool_call_id="c1", tool_name="terminal")
    db.append_message(sid, "assistant", "The build passed with 3 warnings.", reasoning="hidden reasoning")
    with pdb.connect_closing() as conn:
        pid = pdb.create_project(conn, name="Tracker", folders=[str(tmp_path)])

    parser = argparse.ArgumentParser()
    projects_cmd.build_parser(parser.add_subparsers())
    args = parser.parse_args(["project", "save-reply", pid, sid, "--label", "verdict"])
    assert projects_cmd.projects_command(args) == 0
    db.append_message(sid, "user", "thanks")
    db.append_message(sid, "assistant", "Later reply that must not change the snapshot.")

    with pdb.connect_closing() as conn:
        src = pdb.get_source(conn, pid, "verdict")
    assert src.body == "The build passed with 3 warnings."
    assert src.origin_session_id == sid and src.origin_message_id
    expanded = preprocess_context_references("@source:verdict", cwd=str(tmp_path), context_length=100_000).message
    assert "3 warnings" in expanded and "TOOL-PAYLOAD" not in expanded and "hidden reasoning" not in expanded
