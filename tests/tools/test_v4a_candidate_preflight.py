"""V4A rejects deterministic candidate errors before changing any file in a batch."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tools.environments.local import LocalEnvironment
from tools.file_operations import ShellFileOperations
from tools.file_operations_common import ReadResult, WriteResult
from tools.patch_parser import _apply_add, _validate_operations, apply_v4a_operations, parse_v4a_patch


def _apply(patch: str, root: Path):
    env = LocalEnvironment(cwd=str(root), persistent=False)
    try:
        return ShellFileOperations(env).patch_v4a(patch)
    finally:
        env.cleanup()


def _update(path, old="old", new="new"):
    return f"*** Update File: {path}\n@@\n-{old}\n+{new}\n"


@pytest.mark.parametrize("error", [
    "Failed to read file: Permission denied",
    "Terminal environment unavailable: could not stat target",
    "Not a regular file: target",
    "Failed to read file: File not found: target",
    "Binary file (unknown binary, 32 bytes) — cannot display as text.",
])
def test_add_read_failures_do_not_authorize_writes(error):
    operations, parse_error = parse_v4a_patch("*** Add File: target\n+new")
    assert parse_error is None
    file_ops = MagicMock()
    file_ops.read_file_raw.return_value = ReadResult(error=error)
    assert error in "\n".join(_validate_operations(operations, file_ops))
    assert error in _apply_add(operations[0], file_ops).payload
    file_ops.write_file.assert_not_called()


def test_invalid_structured_candidate_blocks_entire_batch(tmp_path):
    good = tmp_path / "good.txt"
    structured = tmp_path / "config.json"
    good.write_text("old\n")
    structured.write_text('{"ok": true}\n')

    result = _apply(_update(good) + _update(structured, '{"ok": true}', '{"ok":'), tmp_path)

    assert result.success is False
    assert good.read_text() == "old\n"
    assert structured.read_text() == '{"ok": true}\n'
    assert "no files were modified" in (result.error or "")
    assert "syntax validation" in (result.error or "")


@pytest.mark.parametrize("filename, content, error_fragment", [
    ("new.json", '{"ok":', "syntax validation"),
    ("new.txt", "\ud800", "lone surrogate"),
    ("new.json", '{"value": NaN}', "uses NaN"),
])
def test_invalid_add_candidate_blocks_earlier_update(tmp_path, filename, content, error_fragment):
    good = tmp_path / "good.txt"
    good.write_text("old\n")
    added = tmp_path / filename
    result = _apply(_update(good) + f"*** Add File: {added}\n+{content}\n", tmp_path)
    assert result.success is False
    assert good.read_text() == "old\n"
    assert "no files were modified" in (result.error or "")
    assert error_fragment in (result.error or "")
    assert not added.exists()


def test_invalid_add_after_delete_leaves_original_intact(tmp_path):
    target = tmp_path / "config.json"
    original = '{"keep": true}\n'
    target.write_text(original)

    result = _apply('*** Delete File: config.json\n*** Add File: config.json\n+{"ok":\n', tmp_path)

    assert not result.success
    assert "no files were modified" in (result.error or "")
    assert "syntax validation" in (result.error or "")
    assert target.read_text() == original


def test_json_constant_gate_uses_the_overlay_baseline(tmp_path):
    target = tmp_path / "legacy.json"
    legacy = '{"value": NaN, "old": true}'
    cleaned = '{"value": null, "old": true}'
    target.write_text(legacy + "\n")

    # The second (aliased) header must see the first edit, not legacy NaN on disk.
    result = _apply(_update(target, legacy, cleaned)
                    + _update("./legacy.json", cleaned, '{"value": -Infinity}'), tmp_path)
    assert result.success is False
    assert target.read_text() == legacy + "\n"
    assert "no files were modified" in (result.error or "")
    assert "uses -Infinity" in (result.error or "")


@pytest.mark.parametrize("baseline", ["null", "NaN"])
def test_move_then_update_keeps_regular_file_json_baseline(tmp_path, baseline):
    source = tmp_path / "original.json"
    destination = tmp_path / "sub" / "moved.json"
    destination.parent.mkdir()
    original = f'{{"value": {baseline}, "old": true}}\n'
    source.write_text(original)
    result = _apply(f"*** Move File: {source} -> {destination}\n"
                    + _update("./sub/moved.json", f'{baseline}, "old": true', 'NaN, "old": false'), tmp_path)
    if baseline == "null":
        assert result.success is False
        assert "no files were modified" in (result.error or "")
        assert "uses NaN" in (result.error or "")
        assert source.read_text() == original and not destination.exists()
    else:
        assert result.success, result.error
        assert not source.exists()
        assert destination.read_text() == '{"value": NaN, "old": false}\n'


@pytest.mark.require_symlinks
@pytest.mark.parametrize("source_text, dest_value", [
    pytest.param('{"v": null, "ok": true}', "NaN", id="legacy-destination"),
    pytest.param('not JSON: "ok": true', "NaN", id="unreliable-syntax"),
    pytest.param('{"v": NaN, "ok": true}', "null", id="strict-destination"),
])
def test_move_relative_symlink_then_update_uses_actual_baseline(tmp_path, source_text, dest_value):
    source_dir, destination_dir = tmp_path / "source", tmp_path / "destination"
    source_dir.mkdir()
    destination_dir.mkdir()
    source_target, destination_target = source_dir / "target.txt", destination_dir / "target.txt"
    source_target.write_text(source_text + "\n")
    original_destination = f'{{"v": {dest_value}, "ok": true}}\n'
    destination_target.write_text(original_destination)
    source, destination = source_dir / "alias.json", destination_dir / "alias.json"
    source.symlink_to("target.txt")

    result = _apply("*** Move File: source/alias.json -> destination/alias.json\n"
                    + _update("./destination/alias.json", '"ok": true', '"ok": false, "new": NaN'), tmp_path)

    assert not source.is_symlink() and destination.is_symlink()
    assert source_target.read_text() == source_text + "\n"
    if dest_value == "NaN":
        assert result.success, result.error
        assert destination_target.read_text() == '{"v": NaN, "ok": false, "new": NaN}\n'
    else:
        # No rollback: the MOVE stays, but apply must still refuse the UPDATE.
        assert not result.success
        assert "Apply phase failed" in (result.error or "") and "uses NaN" in (result.error or "")
        assert destination_target.read_text() == original_destination


@pytest.mark.require_symlinks
def test_moved_symlink_stays_uncertain_across_updates(tmp_path):
    source, dest = tmp_path / "source", tmp_path / "dest"
    source.mkdir()
    dest.mkdir()
    (source / "target.txt").write_text('{"v": null, "ok": true}\n')
    (dest / "target.txt").write_text('{"v": NaN, "ok": true}\n')
    (source / "alias.json").symlink_to("target.txt")

    result = _apply("*** Move File: source/alias.json -> dest/alias.json\n"
                    + _update("dest/alias.json", '"ok": true', '"ok": false')
                    + _update("dest/alias.json", '"ok": false', '"ok": true, "new": NaN'), tmp_path)

    assert result.success, result.error
    assert (dest / "target.txt").read_text() == '{"v": NaN, "ok": true, "new": NaN}\n'


@pytest.mark.require_symlinks
@pytest.mark.parametrize("revisit", [False, True], ids=["fresh-raw-read", "cached-overlay"])
def test_symlink_alias_does_not_preflight_stale_json_candidate(tmp_path, revisit):
    real, alias = tmp_path / "real.json", tmp_path / "alias.json"
    real.write_text('{"a":1,"b":2}\n')
    alias.symlink_to(real.name)
    if revisit:
        # The stale view can also be in the overlay, and the earlier write can be via the link.
        patch = (f"*** Update File: {real}\n@@\n+ \n"
                 + _update(alias, '{"a":1,"b":2}', '["a","b"]')
                 + _update(real, '"a"', '"a","c"'))
    else:
        patch = (_update(real, '{"a":1,"b":2}', '["a","b"]')
                 + _update(alias, '"a"', '"a","c"'))

    result = _apply(patch, tmp_path)

    assert result.success, result.error
    assert alias.is_symlink()
    assert real.read_text().rstrip() == '["a","c","b"]'


@pytest.mark.require_symlinks
@pytest.mark.parametrize("remove", ["delete", "move"])
def test_recreated_referent_does_not_preflight_old_alias_bytes(tmp_path, remove):
    real, alias = tmp_path / "real.json", tmp_path / "alias.json"
    real.write_text('{"a":1,"b":2}\n')
    alias.symlink_to(real.name)
    removal = ("*** Delete File: real.json\n" if remove == "delete"
               else "*** Move File: real.json -> saved.json\n")

    result = _apply(removal + '*** Add File: real.json\n+["a","b"]\n'
                    + _update("alias.json", '"a"', '"a","c"'), tmp_path)

    assert result.success, result.error
    assert alias.is_symlink()
    assert real.read_text().rstrip() == '["a","c","b"]'


@pytest.mark.require_symlinks
@pytest.mark.parametrize("replacement", ["add", "move"])
def test_replaced_referent_revisited_after_alias_write(tmp_path, replacement):
    real, alias = tmp_path / "real.json", tmp_path / "alias.json"
    original = '{"a":1,"b":2}'
    real.write_text(original + "\n")
    alias.symlink_to(real.name)
    if replacement == "add":
        prefix = f"*** Delete File: real.json\n*** Add File: real.json\n+{original}\n"
    else:
        # Distinct initial bytes give the replacement a different snapshot hash.
        (tmp_path / "replacement.json").write_text(original + "\n \n")
        prefix = ("*** Move File: real.json -> saved.json\n"
                  "*** Move File: replacement.json -> real.json\n")

    result = _apply(prefix + _update("alias.json", original, '["a","b"]')
                    + _update("real.json", '"a"', '"a","c"'), tmp_path)

    assert result.success, result.error
    assert alias.is_symlink()
    assert json.loads(real.read_text()) == ["a", "c", "b"]


def test_hook_backend_without_hash_does_not_preflight_stale_alias_text():
    original = '{"a":1,"b":2}'

    class DuckBackend:
        content = original + "\n"

        def read_file_raw(self, path):
            # Both spellings refer to one file, but the backend has no raw-read hash.
            return ReadResult(content=self.content)

        def validate_write_candidate(self, path, content, pre_content):
            if pre_content is not None:
                try:
                    json.loads(content)
                except ValueError:
                    return f"{path}: invalid JSON candidate"
            return None

        def write_file(self, path, content, pre_content=None):
            if error := self.validate_write_candidate(path, content, self.content):
                return WriteResult(error=error)
            self.content = content
            return WriteResult()

    backend = DuckBackend()
    patch = _update("real.json", original, '["a","b"]') + _update("alias.json", '"a"', '"a","c"')
    operations, error = parse_v4a_patch(patch)
    assert error is None

    result = apply_v4a_operations(operations, backend)

    assert result.success, result.error
    assert json.loads(backend.content) == ["a", "c", "b"]


@pytest.mark.require_symlinks
def test_write_through_moved_symlink_can_stale_a_direct_read(tmp_path):
    source, dest = tmp_path / "source", tmp_path / "dest"
    source.mkdir()
    dest.mkdir()
    original = '{"a":1,"b":2}'
    (source / "target.json").write_text(original + "\n \n")
    (dest / "target.json").write_text(original + "\n")
    (source / "alias.json").symlink_to("target.json")

    result = _apply("*** Move File: source/alias.json -> dest/alias.json\n"
                    + _update("dest/alias.json", original, '["a","b"]')
                    + _update("dest/target.json", '"a"', '"a","c"'), tmp_path)

    assert result.success, result.error
    assert (dest / "target.json").read_text() == '["a","c","b"]\n'


@pytest.mark.require_symlinks
def test_uncertain_alias_still_checks_write_policy(tmp_path, monkeypatch):
    safe = tmp_path / "safe"
    safe.mkdir()
    good, outside = safe / "good.txt", tmp_path / "outside.txt"
    good.write_text("old\n")
    outside.write_text("old\n")
    alias = safe / "alias.txt"
    alias.symlink_to(outside)
    monkeypatch.setenv("HERMES_WRITE_SAFE_ROOT", str(safe))

    # The original snapshots are identical, so content cannot be trusted here.
    result = _apply(_update(good) + _update(alias), tmp_path)

    assert not result.success
    assert "no files were modified" in (result.error or "")
    assert "outside HERMES_WRITE_SAFE_ROOT" in (result.error or "")
    assert good.read_text() == outside.read_text() == "old\n"


def test_tilde_add_preflights_at_backend_home(tmp_path, monkeypatch):
    home = tmp_path / "backend-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    good = tmp_path / "good.txt"
    good.write_text("old\n")
    target = home / "bad.json"

    result = _apply(_update(good) + "*** Add File: ~/bad.json\n+{\"ok\":\n", tmp_path)

    assert not result.success
    assert good.read_text() == "old\n" and not target.exists()
    assert "no files were modified" in (result.error or "")
    assert "/backend-home/bad.json" in (result.error or "").replace("\\", "/")
    assert "syntax validation" in (result.error or "")


def test_dry_run_preflights_the_hint_window_match(tmp_path):
    good = tmp_path / "good.txt"
    good.write_text("old\n")
    target = tmp_path / "values.json"
    # The whole-file match is ambiguous and the replacement is already present.
    # Retrying just near the hint would replace one null with an unquoted Infinity.
    original = '[\n  "near",\n  null,\n  "' + "a" * 2500 + '",\n  null,\n  "Infinity,"\n]\n'
    target.write_text(original)
    update = f"*** Update File: {target}\n@@ near @@\n-       null,\n+Infinity,\n"

    result = _apply(_update(good) + update, tmp_path)

    assert not result.success
    assert good.read_text() == "old\n"
    assert target.read_text() == original
    assert "no files were modified" in (result.error or "")
    assert "uses Infinity" in (result.error or "")


def test_write_policy_denial_blocks_entire_batch(tmp_path, monkeypatch):
    hermes_home = tmp_path / "hermes-home"
    hermes_home.mkdir()
    protected = hermes_home / ".env"
    protected.write_text("SECRET=unchanged\n")
    good = tmp_path / "good.txt"
    good.write_text("old\n")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    result = _apply(_update(good) + _update(protected, "SECRET=unchanged", "SECRET=overwritten"), tmp_path)

    assert result.success is False
    assert good.read_text() == "old\n"
    assert "no files were modified" in (result.error or "")
    assert "Write denied" in (result.error or "")
    assert protected.read_text() == "SECRET=unchanged\n"


@pytest.mark.parametrize("denied_operation", ["delete", "oversized_delete", "move_source", "move_destination"])
def test_mutation_policy_denial_blocks_prior_update(tmp_path, monkeypatch, denied_operation):
    allowed = tmp_path / "allowed"
    denied = tmp_path / "denied"
    allowed.mkdir()
    denied.mkdir()
    monkeypatch.setenv("HERMES_WRITE_SAFE_ROOT", str(allowed))

    good = allowed / "good.txt"
    good.write_text("old\n")
    if denied_operation in ("delete", "oversized_delete"):
        target, original = denied / "delete-me.txt", "preserve delete target\n"
        if denied_operation == "oversized_delete":
            monkeypatch.setattr("tools.file_operations._RAW_READ_MAX_BYTES", 64)
            original *= 64
        dest = None
        mutation = f"*** Delete File: {target}\n"
    else:
        if denied_operation == "move_source":
            target, original = denied / "move-source.json", "{malformed json"
            dest = allowed / "moved.json"
        else:
            target, original = allowed / "move-source.txt", "preserve move source\n"
            dest = denied / "move-destination.txt"
        mutation = f"*** Move File: {target} -> {dest}\n"
    target.write_text(original)

    result = _apply(_update(good) + mutation, tmp_path)

    assert result.success is False
    assert good.read_text() == "old\n"
    assert "no files were modified" in (result.error or "")
    assert "denied" in (result.error or "").lower()
    assert target.read_text() == original
    if dest is not None:
        assert not dest.exists()


@pytest.mark.require_symlinks
@pytest.mark.parametrize("op", ["delete", "move"])
def test_mutation_preflight_checks_the_entry_not_only_its_target(tmp_path, monkeypatch, op):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    target = allowed / "target.txt"
    target.write_text("old\n")
    entry = tmp_path / "outside.txt"
    entry.symlink_to(target)
    dest = allowed / "moved.txt"
    monkeypatch.setenv("HERMES_WRITE_SAFE_ROOT", str(allowed))
    mutation = (f"*** Delete File: {entry}\n" if op == "delete" else f"*** Move File: {entry} -> {dest}\n")

    result = _apply(_update(target) + mutation, tmp_path)

    assert not result.success
    assert target.read_text() == "old\n"
    assert "no files were modified" in (result.error or "")
    assert "outside HERMES_WRITE_SAFE_ROOT" in (result.error or "")
    assert entry.is_symlink() and not dest.exists()


def test_move_does_not_validate_existing_file_content_as_a_write_candidate(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_WRITE_SAFE_ROOT", str(tmp_path))
    source = tmp_path / "malformed.json"
    destination = tmp_path / "renamed.json"
    original = b"{not valid JSON\n"
    source.write_bytes(original)

    result = _apply(f"*** Move File: {source} -> {destination}\n", tmp_path)

    assert result.success is True, result.error
    assert not source.exists()
    assert destination.read_bytes() == original


@pytest.mark.parametrize("hook_result, error", [
    pytest.param(True, None, id="truthy-non-error"),
    pytest.param(SimpleNamespace(error=ValueError("not a string")), None, id="non-string-error"),
    pytest.param(SimpleNamespace(error="backend denied write"), "backend denied write", id="result-like-error"),
    pytest.param(RuntimeError("backend hook crashed"), "backend hook crashed", id="exception"),
    pytest.param(RuntimeError(), "preflight failed: RuntimeError", id="empty-exception"),
])
def test_optional_backend_preflight_result(hook_result, error):
    target = "plain.txt"
    file_ops = MagicMock()
    file_ops.read_file_raw.return_value = ReadResult(content="old\n")
    if isinstance(hook_result, Exception):
        file_ops.validate_write_candidate.side_effect = hook_result
    else:
        file_ops.validate_write_candidate.return_value = hook_result
    file_ops.write_file.return_value.error = None
    file_ops.write_file.return_value.lsp_diagnostics = None
    operations, parse_error = parse_v4a_patch(_update(target))
    assert parse_error is None

    result = apply_v4a_operations(operations, file_ops)

    if error:
        assert result.success is False
        assert error in (result.error or "")
        assert "no files were modified" in (result.error or "")
        file_ops.write_file.assert_not_called()
    else:
        assert result.success is True


def test_unmatched_update_does_not_preflight_a_candidate():
    ops, error = parse_v4a_patch(_update("plain.txt", old="missing line"))
    assert error is None
    file_ops = MagicMock()
    file_ops.read_file_raw.return_value = ReadResult(content="old\n")
    file_ops.validate_write_candidate.return_value = "not a candidate"

    result = apply_v4a_operations(ops, file_ops)

    assert not result.success and "hunk 1 (no hint) not found" in (result.error or "")
    assert "not a candidate" not in (result.error or "")
    file_ops.write_file.assert_not_called()
