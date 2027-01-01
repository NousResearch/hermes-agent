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


def test_blank_placeholder_fields_match_patch_shape_contract(tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    path = tmp_path / "placeholders.txt"
    path.write_bytes(b"alpha\nbeta\ngamma\n")
    tid = f"blank-{tmp_path.name}"

    # All blank placeholder shapes match single-edit, deletion, and V4A across approval + device consent.
    all_blanks = (
        [], "", [""], [{}], [{"old_string": "", "new_string": ""}],
        [{"old_string": ""}], [{"new_string": ""}], [{}, {"new_string": ""}],
    )
    v4a = f"*** Begin Patch\n*** Update File: {path}\n@@\n-alpha\n+V4A\n*** End Patch"
    for blank_edits in all_blanks:
        s_args = {"path": str(path), "old_string": "alpha", "new_string": "ALPHA", "edits": blank_edits}
        assert edit_approval.build_edit_proposal("patch", s_args).new_text == "ALPHA\nbeta\ngamma\n"
        summ, det = dispatch._describe("patch", s_args)
        assert "replacements" not in summ and "ALPHA" in det
        v_args = {"patch": v4a, "edits": blank_edits}
        assert "V4A" in edit_approval.build_edit_proposal("patch", v_args).new_text
        assert dispatch._describe("patch", v_args)[0] == "Apply a patch"

    # End-to-end registry dispatch: single edit + blank object, deletion + [""], V4A + blank object.
    out = json.loads(registry.dispatch("patch", {
        "path": str(path), "old_string": "alpha", "new_string": "ALPHA",
        "edits": [{"old_string": "", "new_string": ""}],
    }, task_id=tid))
    assert out.get("success"), out
    out_del = json.loads(registry.dispatch("patch", {
        "path": str(path), "old_string": "ALPHA\n", "new_string": "", "edits": [""],
    }, task_id=tid))
    assert out_del.get("success") and path.read_bytes() == b"beta\ngamma\n", out_del
    path.write_bytes(b"alpha\nbeta\ngamma\n")
    out_v4a = json.loads(registry.dispatch("patch", {"patch": v4a, "edits": [{}]}, task_id=tid))
    assert out_v4a.get("success") and path.read_text(encoding="utf-8").startswith("V4A\n"), out_v4a

    # Real batch with blank single-edit fields succeeds (and builds an approval proposal).
    batch_args = {
        "path": str(path), "edits": [edit("V4A", "ONE"), edit("gamma", "THREE")],
        "old_string": "", "new_string": "", "mode": "", "patch": "",
    }
    proposal = edit_approval.build_edit_proposal("patch", batch_args)
    assert proposal is not None and "ONE\nbeta\nTHREE\n" == proposal.new_text
    raw_batch = registry.dispatch("patch", batch_args, task_id=tid)
    out_batch = json.loads(raw_batch) if isinstance(raw_batch, str) else raw_batch
    assert out_batch.get("success"), out_batch
    assert path.read_text(encoding="utf-8") == "ONE\nbeta\nTHREE\n"

    # Path with only blank edits=[] fails cleanly without mutating disk.
    raw_empty = registry.dispatch("patch", {"path": str(path), "edits": []}, task_id=tid)
    out_empty = json.loads(raw_empty) if isinstance(raw_empty, str) else raw_empty
    assert not out_empty.get("success") and "error" in out_empty
    assert path.read_text(encoding="utf-8") == "ONE\nbeta\nTHREE\n"


def test_batch_verifies_persisted_bytes_after_write(tmp_path, monkeypatch):
    from tools.builtin.files import operations

    monkeypatch.setenv("TERMINAL_ENV", "local")
    path = tmp_path / "post_write_race.txt"
    path.write_bytes(b"alpha\nbeta\n")
    orig_write = operations.ShellFileOperations.write_file

    def clobber_after_write(self, target, content, **kwargs):
        res = orig_write(self, target, content, **kwargs)
        path.write_bytes(b"CLOBBERED\n")
        return res

    monkeypatch.setattr(operations.ShellFileOperations, "write_file", clobber_after_write)
    raw = registry.dispatch("patch", {
        "path": str(path), "edits": [edit("alpha", "A"), edit("beta", "B")],
    }, task_id="post-write-race")
    out = json.loads(raw) if isinstance(raw, str) else raw
    assert not out.get("success"), out
    assert "verification failed" in out.get("error", "").lower()


def test_missing_batch_target_triggers_recovery_hints_and_failure_counter(tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    path = tmp_path / "hints.txt"
    path.write_text("alpha\nbeta\nbeta\n", encoding="utf-8")
    tid = f"batch-hints-{tmp_path.name}"

    # Ambiguous target does not count as missing.
    ambig = json.loads(registry.dispatch("patch", {
        "path": str(path), "edits": [edit("beta", "B")],
    }, task_id=tid))
    assert not ambig.get("success")
    assert "Could not find" not in ambig.get("error", "")
    assert "_hint" not in ambig

    # Three missing-target batches increment the counter and emit the #3 warning.
    for attempt in range(1, 4):
        miss = json.loads(registry.dispatch("patch", {
            "path": str(path), "edits": [edit("missing_token", "X")],
        }, task_id=tid))
        assert not miss.get("success")
        assert "Could not find" in miss.get("error", "")
        if attempt == 3:
            assert "failure #3" in miss.get("_hint", "")

    # A successful batch resets the failure counter.
    ok = json.loads(registry.dispatch("patch", {
        "path": str(path), "edits": [edit("alpha", "ALPHA")],
    }, task_id=tid))
    assert ok.get("success"), ok
    after_reset = json.loads(registry.dispatch("patch", {
        "path": str(path), "edits": [edit("missing_token", "X")],
    }, task_id=tid))
    assert "failure #3" not in after_reset.get("_hint", "")


@pytest.mark.parametrize("enc", ["utf-16-le", "utf-16-be"])
def test_batch_keeps_a_utf16_file_in_its_encoding(tmp_path, monkeypatch, enc):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    path = tmp_path / "file.txt"
    path.write_bytes("\ufeffhead\r\nα\r\ntail\r\n".encode(enc))
    result = json.loads(registry.dispatch("patch", {
        "path": str(path), "edits": [edit("tail", "last"), edit("α\n", "one\ntwo\n")]}))
    assert result.get("success"), result
    assert path.read_bytes() == "\ufeffhead\r\none\r\ntwo\r\nlast\r\n".encode(enc)


@pytest.mark.parametrize("batch", [True, False])
def test_no_op_patch_never_claims_an_external_edit(tmp_path, monkeypatch, batch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    path = tmp_path / "shared.txt"
    task = f"no-op-{tmp_path.name}"
    path.write_text("untouched section", encoding="utf-8")
    # Supply two known versions to the real ledger. The behavior under test
    # is whether a no-op claims a write, independent of the host file clock.
    ledger = tool.file_state.get_ledger()
    resolved = str(path.resolve())
    ledger.saw(task, resolved, tool.file_state.Version("original"), complete=True)
    before = ledger.view_of(task, resolved)
    path.write_text("untouched section plus an external edit", encoding="utf-8")
    external = tool.file_state.Version("external")
    monkeypatch.setattr(tool, "_current_version_for_ops", lambda *args, **kwargs: external)
    replacement = edit("untouched section", "untouched section")
    args = {"edits": [replacement]} if batch else replacement
    raw = registry.dispatch("patch", {"path": str(path), **args}, task_id=task)
    assert isinstance(raw, str)
    receipt = json.loads(raw)
    assert receipt.get("no_change") and receipt["success"], receipt
    assert ledger.view_of(task, resolved) == before
    refused = json.loads(tool.write_file_tool(str(path), "stale replacement", task_id=task))
    assert refused.get("stale_write_blocked") is True, refused
    assert not receipt.get("files_modified")
    assert path.read_text(encoding="utf-8") == "untouched section plus an external edit"
