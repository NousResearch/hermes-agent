"""Public write_file retry contracts through the tool registry."""

import json

import pytest

from acp_adapter.edit_approval import reset_edit_approval_requester, set_edit_approval_requester
from tools.builtin.files.tool import clear_file_ops_cache
from tools.calls import handle_function_call
from tools.registry import registry

ORIGINAL = "first\nsecond\nthird\n"
CONTENT = "".join(f"draft-only row {i:04d}: ok\n" for i in range(3000))


@pytest.fixture
def target(tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    path = tmp_path / "report.txt"
    path.write_text(ORIGINAL)
    yield path
    clear_file_ops_cache("author")
    clear_file_ops_cache("other")


def _call(tool, path, *, task_id="author", session_id="session", **args):
    return json.loads(registry.dispatch(
        tool, {"path": str(path), **args}, task_id=task_id, session_id=session_id,
    ))


def _draft(path):
    result = _call("write_file", path, content=CONTENT)
    assert result.get("error") and result.get("stale_write_blocked") is True
    assert "draft-only" not in json.dumps(result)
    assert isinstance(result.get("draft_id"), str) and result["draft_id"].strip()
    assert path.read_text() == ORIGINAL
    return result["draft_id"]


@pytest.mark.parametrize("partial", [False, True])
def test_retry_requires_full_read_and_succeeds_only_once(target, partial):
    if partial:
        assert not _call("read_file", target, limit=1).get("error")
    draft_id = _draft(target)
    assert _call("write_file", target, draft_id=draft_id).get("error")
    assert target.read_text() == ORIGINAL
    assert not _call("read_file", target).get("error")
    result = _call("write_file", target, draft_id=draft_id)
    assert not result.get("error") and result["verified"] is True
    assert result["files_modified"] == [str(target.resolve())]
    assert target.read_bytes() == CONTENT.encode()

    # Even restoring the original bytes does not revive a consumed draft.
    target.write_text(ORIGINAL)
    assert not _call("read_file", target).get("error")
    assert _call("write_file", target, draft_id=draft_id).get("error")
    assert target.read_text() == ORIGINAL


@pytest.mark.parametrize("mismatch", ["task", "session", "path", "cleanup"])
def test_draft_bound_to_task_session_and_path(target, mismatch):
    draft_id = _draft(target)
    scope = {}
    path = target
    if mismatch == "task":
        scope["task_id"] = "other"
    elif mismatch == "session":
        scope["session_id"] = "other"
    elif mismatch == "path":
        assert not _call("read_file", target).get("error")
        path = target.with_name("other.txt")
        path.write_text(ORIGINAL)
    else:
        clear_file_ops_cache("author")
    assert not _call("read_file", path, **scope).get("error")
    assert _call("write_file", path, draft_id=draft_id, **scope).get("error")
    assert path.read_text() == target.read_text() == ORIGINAL


@pytest.mark.parametrize("deleted", [False, True])
def test_fresh_read_cannot_retarget_draft_to_changed_or_deleted_file(target, deleted):
    draft_id = _draft(target)
    if deleted:
        target.unlink()
        assert _call("read_file", target).get("error")
    else:
        target.write_text("external edit\n")
        assert not _call("read_file", target).get("error")
    assert _call("write_file", target, draft_id=draft_id).get("error")
    if deleted:
        assert not target.exists()
    else:
        assert target.read_text() == "external edit\n"


@pytest.mark.parametrize("args", [{}, {"draft_id": "unknown"}, {"content": ""}, {"content": "new"}])
def test_invalid_arguments_leave_file_intact(target, args):
    draft_id = _draft(target)
    assert not _call("read_file", target).get("error")
    if "content" in args:
        args = {**args, "draft_id": draft_id}
    assert _call("write_file", target, **args).get("error")
    assert target.read_text() == ORIGINAL


def test_shared_task_cannot_review_another_sessions_draft(target):
    draft_id = _draft(target)
    other = _call("write_file", target, content=CONTENT + "other", session_id="other")
    assert other["draft_id"] != draft_id
    assert not _call("read_file", target, offset=1, limit=1).get("error")
    assert not _call("read_file", target, offset=2, session_id="other").get("error")
    assert not _call("read_file", target, session_id="other").get("error")
    assert _call("write_file", target, draft_id=draft_id).get("error")
    assert target.read_text() == ORIGINAL
    # The missing page must actually reach the original reader, not a dedup stub.
    assert "second" in _call("read_file", target, offset=2)["content"]
    assert _call("write_file", target, draft_id=draft_id)["verified"]
    assert target.read_text() == CONTENT


def test_acp_requires_an_explicit_proposal(target):
    proposals = []
    token = set_edit_approval_requester(lambda proposal: proposals.append(proposal) or True)
    try:
        result = json.loads(handle_function_call(
            "write_file", {"path": str(target), "content": CONTENT}, task_id="author", session_id="session"))
        assert result["stale_write_blocked"] and "draft_id" not in result
        assert [proposal.new_text for proposal in proposals] == [CONTENT]
        assert target.read_text() == ORIGINAL
    finally:
        reset_edit_approval_requester(token)


@pytest.mark.parametrize("size", [100, 256_001])
def test_small_or_oversized_write_keeps_plain_refusal(target, size):
    result = _call("write_file", target, content="x" * size)
    assert result["stale_write_blocked"] and "draft_id" not in result
    assert target.read_text() == ORIGINAL


def test_explicit_empty_content_still_truncates(target):
    assert not _call("read_file", target).get("error")
    assert not _call("write_file", target, content="").get("error")
    assert target.read_bytes() == b""
