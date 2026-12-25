"""write_file and both patch modes refuse a mask copied from redacted output (#30962)."""

import pytest

from terminal_backends.local import LocalEnvironment
from tools.builtin.files.operations import ShellFileOperations

ORIGINAL = "OPENAI_API_KEY=real-value\nMODE=dev\n"
SENTINEL = "OPENAI_API_KEY=«redacted:sk-…»"


@pytest.fixture
def ops(tmp_path):
    env = LocalEnvironment(cwd=str(tmp_path), timeout=30)
    yield ShellFileOperations(env, cwd=str(tmp_path))
    env.cleanup()


@pytest.fixture
def target(tmp_path):
    path = tmp_path / "app.env"
    path.write_text(ORIGINAL, encoding="utf-8")
    return path


def _v4a(*lines):
    return "\n".join(("*** Begin Patch", *lines, "*** End Patch"))


@pytest.mark.parametrize("edit, argument", [
    (lambda ops, p: ops.write_file(p, f"{SENTINEL}\nMODE=prod\n"), "content"),
    (lambda ops, p: ops.patch_replace(p, SENTINEL, "OPENAI_API_KEY=new"), "old_string"),
    (lambda ops, p: ops.patch_replace(p, "MODE=dev", f"MODE=dev\n{SENTINEL}"), "new_string"),
    (lambda ops, p: ops.patch_v4a(_v4a(f"*** Update File: {p}", "@@", "-MODE=dev", f"+{SENTINEL}")), "the patch"),
], ids=["write", "replace-old", "replace-new", "v4a"])
def test_placeholder_is_refused_and_the_file_is_untouched(ops, target, edit, argument):
    result = edit(ops, str(target))
    assert result.error and f"{argument} contains" in result.error
    assert target.read_text(encoding="utf-8") == ORIGINAL


def test_one_masked_file_refuses_the_whole_v4a_patch(ops, target, tmp_path):
    added = tmp_path / "added.env"
    result = ops.patch_v4a(_v4a(
        f"*** Update File: {target}", "@@", "-MODE=dev", "+MODE=prod",
        f"*** Add File: {added}", f"+{SENTINEL}"))
    assert result.error
    assert target.read_text(encoding="utf-8") == ORIGINAL
    assert not added.exists()


@pytest.mark.parametrize("edit", [
    lambda ops, p: ops.patch_replace(p, "MODE=dev", "MODE=prod"),
    lambda ops, p: ops.patch_v4a(_v4a(f"*** Update File: {p}", "@@", "-MODE=dev", "+MODE=prod")),
], ids=["replace", "v4a"])
def test_patch_elsewhere_in_a_file_that_already_shows_a_mask_is_applied(ops, target, edit):
    documented = "# keys are logged as sk-pro...wxyz\n"
    target.write_text(documented + ORIGINAL, encoding="utf-8")
    result = edit(ops, str(target))
    assert result.error is None
    assert target.read_text(encoding="utf-8") == documented + ORIGINAL.replace("dev", "prod")
