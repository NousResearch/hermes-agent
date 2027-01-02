"""Offline tests for the Perplexity Pro Mac handoff."""

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest

SCRIPT = (Path(__file__).resolve().parents[2] /
          "optional-skills/research/perplexity-pro/scripts/handoff.py")
spec = importlib.util.spec_from_file_location("handoff", SCRIPT)
handoff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(handoff)
ANSWER = "Available since Python 3.11. [Reference](https://docs.python.org/3/library/tomllib.html)"


@pytest.fixture
def cli(tmp_path):
    def invoke(*args, text="", success=True):
        run = subprocess.run([sys.executable, str(SCRIPT), "--root", str(tmp_path / "inbox"), *args],
                             input=text, capture_output=True, text=True, timeout=10, check=False)
        assert run.returncode == (0 if success else 1), run.stderr
        return json.loads(run.stdout if success else run.stderr)
    return invoke


def test_handoff_resumes_across_processes_and_archives(cli, tmp_path):
    task = tmp_path / "task.txt"
    task.write_text("local detail")
    new = cli("create", "--project", str(tmp_path), "--task-file", str(task), text="When was tomllib added?")
    key = new["id"]
    assert new["state"] == "pending"
    assert cli("list") == [{"id": key, "state": "pending"}]
    context = tmp_path / "inbox" / "requests" / key / "context.json"
    assert json.loads(context.read_text())["project"] == str(tmp_path.resolve())
    assert "context" not in new
    brief = (tmp_path / "inbox" / new["brief"]).read_text()
    assert "local detail" not in brief and str(tmp_path) not in brief
    assert key in brief and "tomllib" in brief
    cli("archive", key, success=False)
    export = tmp_path / "Research output.md"
    export.write_text(f"{key}\n{ANSWER}")
    report = cli("receive", key, "--file", str(export))
    assert report["state"] == "ready"
    assert report["source_count"] == 1
    assert ANSWER in cli("read", key)["answer"]
    assert cli("status", key) == report
    cli("receive", key, text=ANSWER + " changed", success=False)
    archived = cli("archive", key)
    assert (tmp_path / "inbox" / archived["result"]).read_text().strip() == export.read_text()
    assert ((tmp_path / "inbox" / archived["folder"]) / "brief.md").read_text() == brief
    assert not (tmp_path / "inbox" / new["result"]).exists()
    assert cli("list") == []
    cli("receive", key, text=ANSWER, success=False)


def test_manually_saved_answer_can_be_completed(cli, tmp_path):
    new = cli("create", text="Question")
    path = (tmp_path / "inbox" / new["result"])
    path.write_text("Missing citations")
    assert cli("status", new["id"])["state"] == "needs_attention"
    cli("archive", new["id"], success=False)
    path.write_text(f"{new['id']}\n{ANSWER}")
    assert cli("status", new["id"], "--wait", "5")["state"] == "ready"


def test_repair_preserves_incomplete_markdown_and_never_replaces_ready_file(cli, tmp_path):
    key = cli("create", text="Question")["id"]
    result = (tmp_path / "inbox" / cli("status", key)["result"])
    result.write_text("Unfinished export")
    cli("receive", key, "--repair", text="Unrelated", success=False)
    assert result.read_text() == "Unfinished export"
    report = cli("receive", key, "--repair", text=f"{key}\n{ANSWER}")
    assert (tmp_path / "inbox" / report["preserved"]).read_text() == "Unfinished export"
    assert report["state"] == "ready"
    cli("receive", key, "--repair", text=f"{key}\n{ANSWER} edited", success=False)
    assert result.read_text().strip() == f"{key}\n{ANSWER}"


@pytest.mark.parametrize("answer", ["", ANSWER, "ID No direct links [1]", "pr-aaaaaaaaaa\n" + ANSWER,
                                    "ID See https://", "ID https://user:pass@example.org"])
def test_incomplete_or_unrelated_answers_do_not_publish(cli, answer, tmp_path):
    new = cli("create", text="Question")
    cli("receive", new["id"], text=answer.replace("ID", new["id"]), success=False)
    assert cli("status", new["id"])["state"] == "pending"
    assert not (tmp_path / "inbox" / new["result"]).exists()


def test_reject_replayed_brief_and_invalid_id(cli, tmp_path):
    new = cli("create", text="Check https://example.org")
    cli("receive", new["id"], text=(tmp_path / "inbox" / new["brief"]).read_text(), success=False)
    cli("status", "../archive", success=False)
    cli("status", new["id"], "--wait", "901", success=False)


@pytest.mark.platforms("macos", "linux")
def test_symlink_result_is_never_read_or_replaced(cli, tmp_path):
    new = cli("create", text="Question")
    original = tmp_path / "original"
    original.write_text(ANSWER)
    (tmp_path / "inbox" / new["result"]).symlink_to(original)
    assert cli("status", new["id"])["state"] == "needs_attention"
    cli("receive", new["id"], text=ANSWER, success=False)
    assert original.read_text() == ANSWER
    assert (tmp_path / "inbox" / new["brief"]).stat().st_mode & 0o077 == 0


@pytest.mark.platforms("macos")
def test_explicit_app_handoff_and_clipboard_boundary(tmp_path):
    tmp_path.chmod(0o700)
    inbox = handoff.Inbox(tmp_path)
    job = inbox.create("Question", tmp_path, "Private scope")
    key = job["id"]
    with patch.object(handoff.subprocess, "run") as call:
        assert inbox.present(key)["submitted"] is False
        launch, copy = call.call_args_list
        assert launch.args[0] == ["/usr/bin/open", "-a", "Perplexity"]
        assert copy.args[0] == ["/usr/bin/pbcopy"]
        assert copy.kwargs["input"] == (tmp_path / job["brief"]).read_bytes().strip()
        assert b"Private scope" not in copy.kwargs["input"]
        args = argparse.Namespace(clipboard=True, repair=False)
        call.return_value.stdout = ANSWER.encode()
        with pytest.raises(ValueError):
            inbox.receive(key, args)
        assert not (tmp_path / job["result"]).exists()
        call.return_value.stdout = f"{key}\n{ANSWER}".encode()
        assert inbox.receive(key, args)["state"] == "ready"
        assert call.call_args.args[0] == ["/usr/bin/pbpaste"]


def test_metadata_and_selected_answer_omit_private_values(cli, tmp_path):
    task = tmp_path / "context"
    task.write_text("internal project")
    first = cli("create", "--project", str(tmp_path), "--task-file", str(task), text="Question")
    second = cli("create", text="Unrelated")
    key = first["id"]
    answer = (f"{key}\n[Docs](https://example.org/path?key=hidden#more)\n"
              "private@example.invalid\nAuthorization: Bearer specimen\nhttps://alice:secret@example.org/")
    received = cli("receive", key, text=answer)
    listing = cli("list")
    assert {row["id"]: row["state"] for row in listing} == {key: "received", second["id"]: "pending"}
    assert all(set(row) == {"id", "state"} for row in listing)
    metadata = json.dumps([first, received, cli("status", key), listing])
    assert all(s not in metadata for s in ("internal project", str(tmp_path), "example.org", "hidden"))
    public = cli("read", key)["answer"]
    assert "[Docs](https://example.org/path)" in public
    assert all(s not in public for s in ("hidden", "#more", "specimen", "private@", "alice"))
    archive = cli("archive", key)
    assert (tmp_path / "inbox" / archive["result"]).read_text().strip() == answer


@pytest.mark.parametrize("text", ["API_KEY=sample", "owner@example.org", "https://example.org/?token=value"])
def test_private_question_cannot_be_presented(cli, text):
    error = cli("create", text=text, success=False)
    assert text not in json.dumps(error)
    assert not cli("list")


def test_user_root_precedence_and_permissions(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert handoff.default_root() == tmp_path / ".perplexity-pro"
    config = tmp_path / ".config" / "perplexity-pro" / "root"
    config.parent.mkdir(parents=True)
    config.write_text(str(tmp_path / "custom"))
    assert handoff.default_root() == tmp_path / "custom"
    handoff.run(argparse.Namespace(command="init", root=tmp_path / "override"))
    assert (tmp_path / "override" / "requests").is_dir()
    assert not (tmp_path / "custom").exists()


@pytest.mark.platforms("macos", "linux")
def test_shared_root_rejected(tmp_path):
    tmp_path.chmod(0o755)
    with pytest.raises(ValueError, match="owner-only"):
        handoff.Inbox(tmp_path)
