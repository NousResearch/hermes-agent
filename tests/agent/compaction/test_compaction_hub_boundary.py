"""Compaction planning modules reach each name from its owner, never through the orchestration hub (no mocks).

``agent.compaction.conversation_compression`` orchestrates one pass. Planning (``context_compressor``,
``summary``, ``assembly``) must work in a process where that module cannot load at all, and no module in
the package may import a name through it that another module owns: such a hop lets import order and
monkeypatch seams drift between the hub's copy and the owner's.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import textwrap
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parents[3] / "agent" / "compaction"
_HUB = "agent.compaction.conversation_compression"

# Names the hub re-exports from ``persistence.locks`` for the progress-timeout runner and lock waits. Their
# seams belong to the time-to-first-token owner, so they stay on the hub until that owner repoints them.
_WAIT_POLICY_HOPS = frozenset({
    "CompressionCommitFence", "_resolve_lock_api", "request_exceeds_model_window",
    "reset_context_compression_timeout_outcome", "resolve_context_compression_timeouts",
    "run_compress_context_with_progress_timeout",
})
# A process started before the package move holds its own orchestrator under the hub's name; ``/compress``
# finalizes on that held copy (``test_conversation_compression_move_rolling_update``). Retires with the shims.
_PRE_PACKAGE_SEAMS = frozenset({"finalize_context_engine_compression_notification"})


def _hub_owned_names() -> set[str]:
    """Top-level names the hub defines itself (functions, classes, assignments), not ones it imports."""
    tree = ast.parse((_PACKAGE / "conversation_compression.py").read_text(encoding="utf-8"))
    owned: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            owned.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            owned.update(t.id for t in targets if isinstance(t, ast.Name))
    return owned


def test_package_modules_import_only_hub_owned_names_from_the_hub() -> None:
    owned = _hub_owned_names() | _WAIT_POLICY_HOPS | _PRE_PACKAGE_SEAMS
    hops = []
    for path in sorted(_PACKAGE.rglob("*.py")):
        if path.name == "conversation_compression.py" and path.parent == _PACKAGE:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module == _HUB:
                hops += [f"{path.relative_to(_PACKAGE)}:{node.lineno} {a.name}" for a in node.names if a.name not in owned]
    assert hops == [], "import these from their owner module, not the hub:\n" + "\n".join(hops)


def test_planning_runs_in_a_process_that_cannot_load_the_hub() -> None:
    probe = textwrap.dedent(f"""
        import sys

        class _BlockHub:
            def find_spec(self, name, path=None, target=None):
                if name in ({_HUB!r}, "agent.conversation_compression"):
                    raise ImportError("blocked: " + name)
                return None

        sys.meta_path.insert(0, _BlockHub())
        import agent.compaction.context_compressor, agent.compaction.summary, agent.compaction.assembly
        from agent.compaction.assembly import HandoffAndInflightMixin
        from agent.compaction.summary import _salvage_reduce_todo_snapshot
        from agent.compaction.transcript_anchors import _PRUNED_SKILL_RELOAD_NOTICE_HEADER

        messages = [{{"role": "user", "content": "Rename the config loader"}},
                    {{"role": "user", "content": "[IMPORTANT: Background process 7 finished.]"}}]
        snapshot = HandoffAndInflightMixin._latest_user_task_snapshot(messages)
        assert snapshot and "Rename the config loader" in snapshot, snapshot

        notice = _PRUNED_SKILL_RELOAD_NOTICE_HEADER + "\\n- skill-a"
        out = [{{"role": "user", "content": "[Your active task list]\\n\\n" + notice, "_todo_snapshot_synthetic": True}}]
        _salvage_reduce_todo_snapshot(out)
        assert out[0]["content"] == notice, out
        assert {_HUB!r} not in sys.modules
        print("ok")
    """)
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=180, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
