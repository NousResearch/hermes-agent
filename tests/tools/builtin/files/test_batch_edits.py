"""Byte-for-byte batch edit and approval contracts."""

import json

import pytest

from acp_adapter import edit_approval
from tools.builtin.files import tool  # register patch for dispatch
from tools.builtin.files.batch import apply_batch
from tools.registry import registry
from tools.user_device import dispatch


def edit(old, new):
    return {"old_string": old, "new_string": new}


@pytest.mark.parametrize(
    "before, old, new, expected",
    [
        (
            "head\r\nalpha\nbeta\r\ntail\n",
            "alpha\nbeta\r\n",
            "one\ntwo\n",
            "head\r\none\ntwo\r\ntail\n",
        ),
        (
            "head\r\nalpha\nbeta\r\ntail\n",
            "alpha\nbeta\n",
            "one\ntwo\n",
            "head\r\none\ntwo\r\ntail\n",
        ),
        ("head\r\nalpha\nbeta\r\n", "alpha", "one\ntwo", "head\r\none\ntwo\nbeta\r\n"),
        ("head\nalpha\r\nbeta\n", "alpha", "one\ntwo", "head\none\r\ntwo\r\nbeta\n"),
        ("head\r\nalpha", "alpha", "one\ntwo", "head\r\none\r\ntwo"),
        ("alpha\nbeta\r\ntail\n", "alpha\nbeta\n", "beta\n", "beta\r\ntail\n"),
        ("alpha\r\nbeta\n", "\nbeta", "!", "alpha!\n"),
        ("alpha\r\nbeta\n", "alpha\n", "", "beta\n"),
        ("alpha\r\nbeta\n", "alpha\nbeta", "one\ntwo", "one\r\ntwo\n"),
        ("one\rtwo\n", "one", "three", "three\rtwo\n"),
        ("alpha", "alpha", "one\r\ntwo", "one\r\ntwo"),
        ("head\nlast\r\n", "last\r\n", "tail", "head\ntail"),
    ],
)
def test_splice(before, old, new, expected):
    assert apply_batch(before, [edit(old, new)]) == expected


def test_match_original_spans_and_reject_ambiguity():
    assert apply_batch("A\r\nB\n", [edit("B", "A"), edit("A", "B")]) == "B\r\nA\n"
    with pytest.raises(ValueError, match="Edit 2"):
        apply_batch("A\nB\n", [edit("A", "X"), edit("X", "Y")])
    with pytest.raises(ValueError, match="exactly one"):
        apply_batch("x\nx\r\n", [edit("x\n", "changed\n")])
    with pytest.raises(ValueError, match="overlapping"):
        apply_batch("alpha\r\nbeta", [edit("alpha\n", "x"), edit("\nbeta", "y")])


def test_approved_diff_matches_one_registered_write(tmp_path, monkeypatch):
    from tools.builtin.files.operations import ShellFileOperations

    monkeypatch.setenv("TERMINAL_ENV", "local")
    path = tmp_path / "file.txt"
    original = "head\r\nα\nbeta\r\ntail"
    expected = "head\r\none\ntwo\r\nlast"
    path.write_bytes(original.encode("utf-8-sig"))
    args = {
        "path": str(path),
        "edits": [edit("tail", "last"), edit("α\nbeta\n", "one\ntwo\n")],
    }
    proposal = edit_approval.build_edit_proposal("patch", args)
    assert proposal is not None
    assert (proposal.old_text, proposal.new_text) == (original, expected)
    diff = edit_approval.build_acp_edit_tool_call(proposal).content[0]
    assert (diff.oldText, diff.newText) == (original, expected)
    assert path.read_bytes() == original.encode("utf-8-sig")
    writes = []
    write = ShellFileOperations._atomic_write

    def record(self, target, content):
        writes.append(content)
        return write(self, target, content)

    monkeypatch.setattr(ShellFileOperations, "_atomic_write", record)
    out = registry.dispatch("patch", args)
    if isinstance(out, str):
        out = json.loads(out)
    assert out.get("success"), out
    assert len(writes) == 1
    assert path.read_bytes() == proposal.new_text.encode("utf-8-sig")


def test_rejected_batch_does_not_mutate(tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    target = tmp_path / "approval.txt"
    target.write_bytes(b"A\r\nB\n")
    asked = []
    token = edit_approval.set_edit_approval_requester(
        lambda proposal: asked.append(proposal) or False
    )
    try:
        args = {"path": str(target), "edits": [edit("A", "X"), edit("B", "Y")]}
        assert edit_approval.maybe_require_edit_approval("patch", args)
        assert len(asked) == 1 and asked[0].new_text == "X\r\nY\n"
        for invalid in (
            dict(args, old_string="a"),
            dict(args, edits=[]),
            dict(args, edits=[edit("missing", "X")]),
        ):
            assert edit_approval.maybe_require_edit_approval("patch", invalid)
        assert len(asked) == 1
        assert target.read_bytes() == b"A\r\nB\n"
    finally:
        edit_approval.reset_edit_approval_requester(token)


def test_remote_proposal_and_device_consent_show_all_edits(tmp_path):
    target = tmp_path / "host.txt"
    target.write_bytes(b"private host data")
    args = {
        "path": str(target),
        "edits": [edit("alpha", "first"), edit("beta", "second")],
    }
    proposal = edit_approval.build_edit_proposal("patch", dict(args, device="user"))
    assert proposal is not None
    assert proposal.old_text is not None
    assert "alpha" in proposal.old_text and "beta" in proposal.old_text
    assert "first" in proposal.new_text and "second" in proposal.new_text
    assert "private host data" not in proposal.old_text + proposal.new_text
    summary, detail = dispatch._describe("patch", args)
    assert str(target) in summary
    assert all(word in detail for word in ("alpha", "first", "beta", "second"))
    assert detail.index("first") < detail.index("beta")


def test_batch_patch_rejects_concurrent_write_during_preparation(tmp_path, monkeypatch):
    from tools.builtin.files import operations

    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", tmp_path.as_posix())
    path = tmp_path / "batch_race.txt"
    path.write_bytes(b"\xef\xbb\xbfhead\r\nalpha\nbeta\r\ntail\n")
    raw = registry.dispatch("patch", {
        "path": path.as_posix(),
        "edits": [edit("alpha\nbeta", "one\ntwo"), edit("tail", "end")],
    }, task_id=tmp_path.name)
    out = json.loads(raw) if isinstance(raw, str) else raw
    assert out.get("success"), out
    assert path.read_bytes() == b"\xef\xbb\xbfhead\r\none\ntwo\r\nend\n"

    orig_probe = operations.ShellFileOperations._probe_write_target

    def race_probe(self, target, pre_content, want_pre):
        res = orig_probe(self, target, pre_content, want_pre)
        path.write_bytes(b"EXTERNAL\n")
        return res

    monkeypatch.setattr(operations.ShellFileOperations, "_probe_write_target", race_probe)
    raw2 = registry.dispatch("patch", {
        "path": path.as_posix(),
        "edits": [edit("one\ntwo", "x\ny"), edit("end", "z")],
    }, task_id=tmp_path.name)
    out2 = json.loads(raw2) if isinstance(raw2, str) else raw2
    assert not out2.get("success")
    assert "changed during patch preparation" in out2.get("error", "")
    assert path.read_bytes() == b"EXTERNAL\n"
