"""write_file near-duplicate hint (tools/builtin/files/near_duplicate.py)."""

import json
from unittest.mock import MagicMock, patch

from terminal_backends.local import LocalEnvironment
from tools.builtin.files.near_duplicate import find_near_duplicate


def _module(seed: int, lines: int = 40) -> str:
    return "".join(f"def fn_{seed}_{i}(x):\n    return x + {i}\n\n" for i in range(lines))


def test_new_file_that_copies_a_sibling_is_flagged_and_a_fresh_one_is_not(tmp_path):
    original = _module(seed=1)
    (tmp_path / "utils.py").write_text(original, encoding="utf-8")
    # utils2.py: same module with two functions changed — the accidental-parallel-copy shape.
    copy = original.replace("return x + 3\n", "return x * 3\n").replace("return x + 7\n", "return x - 7\n")

    match = find_near_duplicate(str(tmp_path / "utils2.py"), copy)
    assert match is not None
    sibling, ratio, _shared = match
    assert sibling == "utils.py" and ratio >= 0.85

    # Different content of similar size, and a different extension, both stay silent.
    assert find_near_duplicate(str(tmp_path / "other.py"), _module(seed=2)) is None
    assert find_near_duplicate(str(tmp_path / "utils.txt"), copy) is None
    # An EXISTING target is an overwrite, not a new copy: never flagged here.
    assert find_near_duplicate(str(tmp_path / "utils.py"), copy) is None

    # Blank lines are not shared content: 90 of them around 10 unrelated lines is no copy, while the
    # same layout around the same 10 lines still is, and only those 10 are counted.
    def spaced(word: str) -> str:
        return "\n" * 45 + "  \n" * 45 + "".join(f"{word} = {i}  # padding padding\n" for i in range(10))

    (tmp_path / "blank.cfg").write_text(spaced("alpha"), encoding="utf-8")
    assert find_near_duplicate(str(tmp_path / "blank2.cfg"), spaced("bravo")) is None
    assert find_near_duplicate(str(tmp_path / "blank2.cfg"), spaced("alpha")) == ("blank.cfg", 1.0, 10)

    # Credentials are never compared against or named, by file name or by folder.
    for cred in ("server.key", "credentials.json"):
        (tmp_path / cred).write_text(original, encoding="utf-8")
        assert find_near_duplicate(str(tmp_path / ("copy_" + cred)), copy) is None, cred
    (tmp_path / ".aws").mkdir()
    (tmp_path / ".aws" / "config.py").write_text(original, encoding="utf-8")
    assert find_near_duplicate(str(tmp_path / ".aws" / "config2.py"), copy) is None


def test_write_file_result_carries_hint_only_for_local_env(tmp_path):
    from tools.builtin.files.tool import write_file_tool

    original = _module(seed=3)
    (tmp_path / "handler.py").write_text(original, encoding="utf-8")
    target = tmp_path / "handler_new.py"

    ops = MagicMock()
    ops.env = MagicMock(spec=LocalEnvironment, uses_host_filesystem=True)
    ops.write_file.return_value.to_dict.side_effect = lambda: {"bytes_written": len(original)}
    ops.read_file_raw.return_value = MagicMock(error="not found", content=None)
    with patch("tools.builtin.files.tool._get_file_ops", return_value=ops), \
            patch("tools.builtin.files.tool._resolve_or_none", return_value=str(target)):
        result = json.loads(write_file_tool(str(target), original))
    assert "handler.py" in result["hint"] and "parallel copy" in result["hint"]
    ops.write_file.assert_called_once()  # advisory: the write still happened

    # Remote/sandbox backends target a different filesystem: the host scan must not run. A plugin's
    # sandboxed shell is a LocalEnvironment too, and says so only through uses_host_filesystem.
    for env in (object(), MagicMock(spec=LocalEnvironment, uses_host_filesystem=False)):
        ops.env = env
        with patch("tools.builtin.files.tool._get_file_ops", return_value=ops), \
                patch("tools.builtin.files.tool._resolve_or_none", return_value=str(target)):
            result = json.loads(write_file_tool(str(target), original))
        assert "hint" not in result
