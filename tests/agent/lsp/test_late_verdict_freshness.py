"""A late LSP verdict about a file changed outside the file tools since (a shell command, a script) is
dropped; one about a file another write_file / patch changed is still delivered."""
from __future__ import annotations

from agent.lsp import deferred
from terminal_backends.local import LocalEnvironment
from tools.builtin.files.operations import ShellFileOperations


def test_late_verdict_dropped_only_when_the_file_changed_outside_the_file_tools(tmp_path):
    files = {name: tmp_path / f"{name}.py" for name in ("kept", "rewritten_by_tool", "edited_in_shell")}
    for name, f in files.items():
        f.write_text("x = bad\n", encoding="utf-8")
        deferred.record_write(str(f), "x = bad\n")
        deferred.post("session", str(f), f"errors in {name}", None)
    # Another session's write_file, one that does not even parse (no lint or LSP check runs for it).
    result = ShellFileOperations(LocalEnvironment(str(tmp_path))).write_file(
        str(files["rewritten_by_tool"]), "x = bad\ny = (\n")
    assert result.error is None
    files["edited_in_shell"].write_text("x = 2\n", encoding="utf-8")  # sed / heredoc after the write

    for i in range(600):  # unrelated writes past the tracking cap must not forget a queued verdict's file
        deferred.record_write(str(tmp_path / f"other{i}.py"), "")

    delivered = dict(deferred.pop_notes("session"))
    assert delivered == {str(files["kept"]): "errors in kept",
                         str(files["rewritten_by_tool"]): "errors in rewritten_by_tool"}
