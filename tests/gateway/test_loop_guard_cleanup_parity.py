"""Caller attribution survives the startup-guard extraction."""
import importlib.util
from pathlib import Path
from traceback import FrameSummary

import pytest

from hermes_cli._startup_fast import project_root_str


@pytest.mark.parametrize("alias_import", [False, True], ids=["canonical", "symlink"])
def test_loop_guard_attributes_storage_calls_to_external_caller(tmp_path, alias_import):
    root = Path(project_root_str())
    if alias_import:
        alias = tmp_path / "checkout"
        try:
            alias.symlink_to(root, target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"Directory symlinks unavailable: {exc}")
        root = alias
    spec = importlib.util.spec_from_file_location(
        "loop_guard_attribution_probe", root / "hermes_state_loop_guard.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    callers = []
    for function in ("first_caller", "second_caller"):
        caller = FrameSummary(str(root / "gateway/session_authority.py"), 100, function)
        stack = [
            caller,
            FrameSummary(str(root / "hermes_state.py"), 300, "_read_ctx"),
            FrameSummary(str(root / "hermes_state_loop_guard.py"), 90, "wrapped"),
        ]
        assert module._caller(stack) is caller
        callers.append(module._caller(stack).name)
    assert callers == ["first_caller", "second_caller"]
    # A call through a backend repository is attributed past the repository and the holder.
    caller = FrameSummary(str(root / "gateway/session_authority.py"), 120, "repository_caller")
    stack = [
        caller,
        FrameSummary(str(root / "persistence/sqlite/conversation/sessions.py"), 680, "get"),
        FrameSummary(str(root / "persistence/sqlite/_holder.py"), 950, "_read_retrying_ioerr"),
        FrameSummary(str(root / "hermes_state_loop_guard.py"), 90, "_read_ctx"),
    ]
    assert module._caller(stack) is caller
    # An unrelated file sharing a storage-module basename or package path remains attributable.
    foreign = FrameSummary(str(tmp_path / "foreign/hermes_state.py"), 1, "foreign_call")
    assert module._caller([foreign]) is foreign
    foreign = FrameSummary(str(tmp_path / "foreign/persistence/sqlite/_holder.py"), 1, "foreign_call")
    assert module._caller([foreign]) is foreign
