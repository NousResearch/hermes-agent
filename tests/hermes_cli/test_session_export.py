import json
import sys

import pytest

from hermes_cli.session_export import export_record_count, render_sessions_export
from hermes_cli.session_export_html import (
    _generate_messages_html,
    generate_multi_session_html_export,
)


def _sample_session():
    return {
        "id": "sess-123",
        "source": "cli",
        "model": "test/model",
        "title": "Debug auth flow",
        "started_at": 1700000000,
        "message_count": 5,
        "messages": [
            {
                "id": 1,
                "role": "system",
                "content": "hidden system context",
                "timestamp": 1700000000,
            },
            {
                "id": 2,
                "role": "user",
                "content": "Why is login broken?",
                "timestamp": 1700000001,
                "platform_message_id": "evt-2",
            },
            {
                "id": 3,
                "role": "assistant",
                "content": "I will inspect the auth middleware.",
                "timestamp": 1700000002,
            },
            {
                "id": 4,
                "role": "tool",
                "tool_name": "read_file",
                "content": "def redirect_after_login(): pass",
                "timestamp": 1700000003,
            },
            {
                "id": 5,
                "role": "user",
                "content": [{"type": "text", "text": "Only show me the prompts."}],
                "timestamp": 1700000004,
            },
        ],
    }










def test_html_export_escapes_tool_call_names():
    payload = '<img src=x onerror="alert(document.domain)">'

    rendered = _generate_messages_html(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": payload, "arguments": "<b>x</b>"},
                    }
                ],
            }
        ]
    )

    assert payload not in rendered
    assert '&lt;img src=x onerror=&quot;alert(document.domain)&quot;&gt;' in rendered
    assert "&lt;b&gt;x&lt;/b&gt;" in rendered




def test_export_record_count_switches_unit_for_prompt_only_exports():
    assert export_record_count([_sample_session()]) == (1, "session")
    assert export_record_count([_sample_session()], only="user-prompts") == (
        2,
        "prompt",
    )


def test_sessions_export_cli_prompt_only_stdout(monkeypatch, capsys, tmp_path):
    import hermes_cli.main as main_mod
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = tmp_path / "state.db"
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, "sess-123", "cli")
        seed_messages(store, "sess-123", *({"role": message["role"], "content": message["content"]}
                                           for message in _sample_session()["messages"]))
    before = path.read_bytes()
    monkeypatch.setattr(
        sys,
        "argv",
        ["hermes", "sessions", "export", "-", "--session-id", "sess", "--only", "user-prompts"],
    )

    main_mod.main()

    output = capsys.readouterr().out
    records = [json.loads(line) for line in output.splitlines()]
    assert [record["text"] for record in records] == [
        "Why is login broken?",
        "Only show me the prompts.",
    ]
    assert path.read_bytes() == before


def _seed_three_turns(tmp_path, home_dir):
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session
    key = "sk-proj-" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8S9t0"
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, "share-1", "cli")
        seed_messages(store, "share-1",
            {"role": "user", "content": "NEIGHBOUR_Q1"}, {"role": "assistant", "content": "NEIGHBOUR_A1"},
            {"role": "user", "content": "NEIGHBOUR_Q2 read my notes"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": "HIDDEN_TOOL", "arguments": json.dumps({"path": f"{home_dir}/notes.md"})}}]},
            {"role": "tool", "content": "HIDDEN_RESULT", "tool_call_id": "c1"},
            {"role": "assistant", "content": [
                {"type": "text", "text": f"Summary of {home_dir}/notes.md: use {key}. "
                                         f'Also "{home_dir}/My Docs/plan v2.md", src/app and deploy.md.'},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}]},
            {"role": "user", "content": "NEIGHBOUR_Q3"}, {"role": "assistant", "content": "NEIGHBOUR_A3"})
    return key


def test_sessions_export_reply_shares_only_the_chosen_answer(monkeypatch, capsys, tmp_path):
    """Sharing the middle reply of a three-turn chat shows no neighbouring message, tool call,
    credential, home path or attachment; an out-of-range reply writes nothing."""
    import hermes_cli.main as main_mod
    home_dir = str(tmp_path / "userhome")
    monkeypatch.setenv("HOME", home_dir)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    key = _seed_three_turns(tmp_path, home_dir)
    out = tmp_path / "reply.jsonl"
    monkeypatch.setattr(sys, "argv", ["hermes", "sessions", "export", str(out), "--session-id", "share-1",
                                      "--reply", "2"])
    main_mod.main()
    text = out.read_text(encoding="utf-8")
    record = json.loads(text)
    assert record["reply"] == 2 and record["attachments_omitted"] == 1
    assert record["text"].startswith("Summary of ~/notes.md: use ")
    for leaked in ("NEIGHBOUR", "HIDDEN", key, home_dir, "base64", "share-1"):
        assert leaked not in text

    missing = tmp_path / "none.md"
    monkeypatch.setattr(sys, "argv", ["hermes", "sessions", "export", str(missing), "--session-id", "share-1",
                                      "--reply", "4", "--format", "md"])
    capsys.readouterr()
    with pytest.raises(SystemExit) as exited:
        main_mod.main()
    assert exited.value.code == 1
    assert "this session has 3 turns" in capsys.readouterr().out
    assert not missing.exists()


def test_sessions_export_publish_reply_previews_scope_and_cancel_sends_nothing(monkeypatch, capsys, tmp_path):
    """--publish previews the destination, an estimated audience that honours a restrictive umask, and
    exactly the text it then writes; a "no" leaves the recipient folder empty, a "yes" delivers only the
    middle reply with no local path left in it."""
    import builtins
    import os
    import hermes_cli.main as main_mod
    home_dir = str(tmp_path / "userhome")
    monkeypatch.setenv("HOME", home_dir)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    key = _seed_three_turns(tmp_path, home_dir)
    recipient = tmp_path / "recipient-share"
    recipient.mkdir(mode=0o755)
    argv = ["hermes", "sessions", "export", "--session-id", "share-1", "--reply", "2", "--format", "md",
            "--publish", f"folder:{recipient}"]
    umask_readable = os.path.exists("/proc/self/status")
    old_umask = os.umask(0o077)  # the test's own setup: the CLI under test only reads it
    try:
        for answer, published in (("n", False), ("y", True)):
            monkeypatch.setattr(builtins, "input", lambda _prompt, a=answer: a)
            monkeypatch.setattr(sys, "argv", argv)
            try:
                main_mod.main()
            except SystemExit as exited:
                assert exited.value.code in (0, None)
            out = capsys.readouterr().out
            assert "Estimate limits:" in out and "not exhaustive" in out
            if umask_readable:  # read from /proc, never by setting the process umask
                assert "Estimated reader: only account" in out and "file mode 0600" in out
            else:
                assert "Estimated reader: unknown" in out
            files = list(recipient.iterdir())
            assert len(files) == (1 if published else 0), out
    finally:
        os.umask(old_umask)
    shared = files[0].read_text(encoding="utf-8")
    assert files[0].stat().st_mode & 0o077 == 0  # the umask narrowed the file; nothing widened it
    assert shared.rstrip("\n") in out  # the preview showed exactly what was written
    assert shared.startswith("# Reply from Hermes") and "Summary of «path»: use " in shared
    assert 'Also "«path»", «path» and «path».' in shared
    for leaked in ("NEIGHBOUR", "HIDDEN", key, home_dir, "notes.md", "~/", "My Docs", "plan v2", "src/app",
                   "deploy.md", "base64", "share-1"):
        assert leaked not in shared


def test_publish_scrubs_every_local_path_but_keeps_urls_and_prose():
    from hermes_cli.session_export_publish import scrub_local_paths
    text = ("See ~/notes/deploy.md, /etc/app/config.yaml, C:\\Users\\demo\\app.py, D:/data/x.csv, "
            "\\\\server\\team\\plan.docx, file:///srv/x.txt, ./run.sh, ../lib/util.py and src/app/main.py. "
            "Quoted: \"C:\\Program Files\\Demo App\\config.ini\", '~/My Docs/plan v2.md', `src/my module/x.py`. "
            "Bare: src/app, lib/core, deploy.md. "
            "Docs: https://example.com/a/b/c.html and/or TCP/IP, A/B, 24/7, $5/month, w/o, read/write, "
            "Node.js, example.com, e.g. a@b.com, v1.2.3, it's 'quoted prose'.")
    scrubbed, count = scrub_local_paths(text)
    assert count == 15, scrubbed
    assert scrubbed == ("See «path», «path», «path», «path», «path», «path», «path», «path» and «path». "
                        "Quoted: \"«path»\", '«path»', `«path»`. Bare: «path», «path», «path». "
                        "Docs: https://example.com/a/b/c.html and/or TCP/IP, A/B, 24/7, $5/month, w/o, read/write, "
                        "Node.js, example.com, e.g. a@b.com, v1.2.3, it's 'quoted prose'.")
