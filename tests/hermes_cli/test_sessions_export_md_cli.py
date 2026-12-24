import sys

import pytest

from persistence_assembly import open_persistence, open_persistence_reader, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session


def test_sessions_export_md_writes_single_session(monkeypatch, tmp_path, capsys):
    import hermes_cli.main as main_mod

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = tmp_path / "state.db"
    sid = "20260706_123456_abcd1234"
    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, sid, "cli", title="Export CLI Test")
        seed_messages(db, sid, {"role": "user", "content": "hello"})
    before = path.read_bytes()
    monkeypatch.setattr(sys, "argv", [
        "hermes", "sessions", "export", "--format", "md",
        "--session-id", "20260706_123456", str(tmp_path / "exports"),
    ])

    main_mod.main()

    output = capsys.readouterr().out
    files = list((tmp_path / "exports").glob("*.md"))
    assert len(files) == 1
    text = files[0].read_text(encoding="utf-8")
    assert "# Export CLI Test" in text
    assert "hello" in text
    assert path.read_bytes() == before
    assert "Exported 1 session" in output
    assert "1 message" in output
    assert str(files[0]) in output


def test_sessions_export_verified_delete_keeps_file(monkeypatch, tmp_path, capsys):
    import hermes_cli.main as main_mod
    from hermes_cli.session_export import to_legacy_export_dict
    from hermes_cli.session_export_md import verify_export_file

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = tmp_path / "state.db"
    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, "delete-me", "cli")
        seed_messages(db, "delete-me", {"role": "user", "content": "retain this exported payload"})
        export = db.maintenance.export_session("delete-me")
        assert export is not None
        original = to_legacy_export_dict(export)
    monkeypatch.setattr(sys, "argv", [
        "hermes", "sessions", "export", "--format", "md",
        "--session-id", "delete-me", "--delete-after-verified", "--yes",
        str(tmp_path / "exports"),
    ])

    main_mod.main()

    files = list((tmp_path / "exports").glob("*.md"))
    assert len(files) == 1
    assert verify_export_file(files[0], original)[0]
    with open_persistence_reader(path) as db:
        assert db.sessions.get("delete-me") is None
    assert "Deleted exported session" in capsys.readouterr().out


def test_sessions_export_redact_scrubs_secrets(monkeypatch, tmp_path):
    """Redaction affects the exported file, never the stored transcript."""
    import hermes_cli.main as main_mod

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    secret = "sk-proj-Zz12345678901234567890123456789012345678"
    path = tmp_path / "state.db"
    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, "s1", "cli")
        seed_messages(db, "s1", {"role": "tool", "content": f"api key: {secret}", "tool_name": "terminal"})
    before = path.read_bytes()
    monkeypatch.setattr(sys, "argv", [
        "hermes", "sessions", "export", "--format", "md",
        "--session-id", "s1", "--redact", str(tmp_path / "exports"),
    ])

    main_mod.main()

    files = list((tmp_path / "exports").glob("*.md"))
    assert len(files) == 1
    text = files[0].read_text(encoding="utf-8")
    assert secret not in text
    assert "api key:" in text
    assert path.read_bytes() == before


@pytest.mark.parametrize("extra", [
    ["--format", "jsonl", "--source", "desktop"],
    ["--format", "jsonl", "--session-id", "keep-me"],
    ["--format", "html", "--session-id", "keep-me"],
    ["--format", "trace", "--source", "desktop"],
    ["--format", "jsonl", "--only", "user-prompts", "--source", "desktop"],
    ["--format", "md", "--only", "user-prompts", "--session-id", "keep-me"],
    ["--format", "html", "--source", "desktop"],
    ["--format", "trace", "--session-id", "keep-me"],
    ["--format", "qmd", "--only", "user-prompts", "--session-id", "keep-me"],
])
@pytest.mark.parametrize("dry_run", [False, True])
def test_sessions_export_refuses_delete_after_verified_where_it_cannot_delete(monkeypatch, tmp_path, capsys,
                                                                              extra, dry_run):
    """Only md/qmd with --session-id verify and delete; every other export refuses the flag instead of
    exporting, keeping the session and exiting 0."""
    import hermes_cli.main as main_mod

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = tmp_path / "state.db"
    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, "keep-me", "desktop")
        seed_messages(db, "keep-me", {"role": "user", "content": "hello"})
    monkeypatch.setattr(sys, "argv", [
        "hermes", "sessions", "export", *extra, "--delete-after-verified", "--yes",
        *(["--dry-run"] if dry_run else []), str(tmp_path / "exports"),
    ])

    with pytest.raises(SystemExit) as exit_info:
        main_mod.main()

    assert exit_info.value.code == 1
    assert "--delete-after-verified is only supported" in capsys.readouterr().out
    assert not (tmp_path / "exports").exists() or not any((tmp_path / "exports").iterdir())
    with open_persistence_reader(path) as db:
        assert db.sessions.get("keep-me") is not None


@pytest.mark.parametrize("extra", [
    ["--format", "jsonl"],
    ["--format", "trace"],
    ["--format", "jsonl", "--only", "user-prompts"],
])
def test_sessions_export_refuses_delete_after_verified_on_a_fresh_profile(monkeypatch, tmp_path, capsys, extra):
    """With no store yet, the refusal still comes first instead of "No sessions found." and exit 0."""
    import hermes_cli.main as main_mod

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(sys, "argv", [
        "hermes", "sessions", "export", *extra, "--delete-after-verified", "--yes", str(tmp_path / "exports"),
    ])

    with pytest.raises(SystemExit) as exit_info:
        main_mod.main()

    assert exit_info.value.code == 1
    assert "--delete-after-verified is only supported" in capsys.readouterr().out
    assert not (tmp_path / "state.db").exists()
