"""Folding the four legacy helper modules keeps processes that started before ``hermes update`` working.

Each case runs in a fresh interpreter that first plays the pre-update process: it holds what that process
had already imported, then loads the updated modules from disk.

* An idle TUI or gateway (or a cron scheduler that has not built an agent yet) started on the previous
  release already holds ``agent.compaction.policy``,
  ``session``, ``attempt`` and ``assembly``, without the folded names. Every module that loads after the
  update, and every lazy import a running process makes, must still import cleanly. So callers import the
  folded names from the new ``agent.compaction._*`` modules, never from those four owners.
* A process started on an older release holds a ``tools.todo_tool`` and ``session_rules.turns`` without the
  newer markers. It reaches ``agent.compaction._scaffolding`` through ``agent.replay_cleanup`` (forwarded to
  ``assembly``), so that module must load with fallbacks equal to the live marker text.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
OWNERS = ("attempt", "policy", "session", "assembly")  # dependency order: each loads only stale owners


def _run(code: str) -> str:
    proc = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=REPO, capture_output=True,
                          text=True, check=False, timeout=300)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout


# Loads each owner the way the previous release shipped it: the current source minus its re-export of the
# folded module, so the cached copy lacks exactly the folded names. Nothing under ``agent.compaction._*``
# may be loaded by that.
_PRECACHE_OWNERS = f"OWNERS = {OWNERS!r}\n" + """
import ast, importlib, importlib.util, sys
from pathlib import Path

def precache(owner):
    name = f"agent.compaction.{owner}"
    path = Path("agent/compaction") / f"{owner}.py"
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines(keepends=True)
    for node in ast.parse(source).body:
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("agent.compaction._"):
            for i in range(node.lineno - 1, node.end_lineno):
                lines[i] = "\\n"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile("".join(lines), str(path), "exec"), module.__dict__)
    setattr(importlib.import_module("agent.compaction"), owner, module)
    return module

stale = {owner: precache(owner) for owner in OWNERS}
assert not hasattr(stale["policy"], "in_place_compaction")
assert not [n for n in ("MAX_TAIL_MESSAGE_FLOOR", "TAIL_MAX_THRESHOLD_FRACTION", "tail_soft_ceiling",
                        "lean_trigger_limit", "min_tail_rows") if hasattr(stale["policy"], n)]
assert not hasattr(stale["session"], "context_engine_persistence")
assert not hasattr(stale["attempt"], "revalidate_compression_feasibility")
assert not hasattr(stale["assembly"], "is_user_role_scaffolding")
assert not [n for n in sys.modules if n.startswith("agent.compaction._")]
"""

# What loads after the update: entry modules a first prompt imports, the canary lazy-import sites
# (through the generated shims) and every module that imports a folded name.
_ENTRY_IMPORTS = [
    "import agent.agent_init",
    "import agent.conversation_compression",
    "import agent.compaction.conversation_compression",
    "import agent.compaction.context_compressor",
    "import agent.turn_context",
    "import agent.route_binding",
    "import agent.compaction.turn.preflight_flow",
    "import agent.compaction.persistence.recovery",
    "import agent.compaction.transcript_anchors",
    "import agent.compaction.conversation_compression_reply_anchor",
    "import agent.compaction.row_kinds",
    "import agent.compaction.summary",
    "import agent.compaction.skills",
    "import agent.shell_hooks.rewake",
    "import agent.completion_notices.rendering",
]
_LAZY_IMPORTS = [
    "from agent.compaction.conversation_compression_feasibility import revalidate_compression_feasibility",
    "from agent.compaction.conversation_compression_scaffolding import is_user_role_scaffolding, without_merged_todo_snapshot",
    "from agent.compaction.conversation_compression_scaffolding import _strip_stale_todo_snapshot, _todo_snapshot_is_only_content",
    "from agent.conversation_compression_feasibility import ensure_compression_feasibility_checked",
    "from agent.conversation_compression_scaffolding import close_todo_snapshot",
    "from agent.conversation_compression import finalize_context_engine_compression_notification",
]


@pytest.mark.parametrize("order", ["entry_first", "lazy_first"])
def test_precached_owners_never_break_a_later_import(order: str) -> None:
    statements = _ENTRY_IMPORTS + _LAZY_IMPORTS if order == "entry_first" else _LAZY_IMPORTS + _ENTRY_IMPORTS
    _run(_PRECACHE_OWNERS + f"""
for statement in {statements!r}:
    exec(statement, {{}})
# The stale owners stay cached (nothing reloaded them), and the folded names came from the new modules.
assert all(sys.modules[f"agent.compaction.{{owner}}"] is stale[owner] for owner in stale)
from agent.agent_init import _parse_compression_config
from agent.compaction._in_place import in_place_compaction
assert in_place_compaction({{"in_place": False}}) is True
from agent.compaction._feasibility import revalidate_compression_feasibility
from types import SimpleNamespace
agent = SimpleNamespace(compression_enabled=False, context_compressor=object())
revalidate_compression_feasibility(agent)
assert agent._compression_feasibility_checked is True
# The compressor loaded beside the stale policy builds and prices its tail from the fresh _tail_limits.
from agent.compaction.context_compressor import ContextCompressor
cc = ContextCompressor(model="test-model", config_context_length=256_000, quiet_mode=True)
assert cc._tail_soft_ceiling(10_000) == 15_000
""")


def test_scaffolding_loads_beside_a_cached_older_todo_tool_and_turns() -> None:
    from session_rules.turns import HOOK_WAKE_PREFIX
    from tools.todo_tool import TODO_INJECTION_FOOTER

    _run(f"""
import sys
import session_rules.turns, tools.todo_tool
# The older release's cached modules predate these names.
del tools.todo_tool.TODO_INJECTION_FOOTER
del session_rules.turns.HOOK_WAKE_PREFIX
del session_rules.turns.user_row_provenance
assert "agent.compaction.assembly" not in sys.modules and "agent.compaction._scaffolding" not in sys.modules
from agent.replay_cleanup import canonicalize_replay_history
messages = [{{"role": "user", "content": "hello"}},
            {{"role": "assistant", "content": "", "tool_calls": [{{"id": "c1", "type": "function",
              "function": {{"name": "terminal", "arguments": "{{}}"}}}}]}}]
assert canonicalize_replay_history(messages)[0] == {{"role": "user", "content": "hello"}}
from agent.compaction import _scaffolding as s
assert s.HOOK_WAKE_PREFIX == {HOOK_WAKE_PREFIX!r} and s.TODO_INJECTION_FOOTER == {TODO_INJECTION_FOOTER!r}
assert s.user_row_provenance is None
snapshot = s.close_todo_snapshot(tools.todo_tool.TODO_INJECTION_HEADER + "\\n- [ ] a")
assert snapshot.endswith("\\n" + {TODO_INJECTION_FOOTER!r})
assert s._strip_stale_todo_snapshot("hi\\n\\n" + snapshot + "\\n\\nafter") == "hi\\n\\nafter"
assert s.is_user_role_scaffolding({{"role": "user", "content": snapshot}})
assert s.is_user_role_scaffolding({{"role": "user", "content": {HOOK_WAKE_PREFIX!r} + " Output 1."}})
assert s.is_user_role_scaffolding({{"role": "user", "content": "hi", "_todo_snapshot_synthetic": True}})
assert not s.is_user_role_scaffolding({{"role": "user", "content": "plain words"}})
""")


def test_new_helper_modules_stay_light_and_the_owners_reexport_them() -> None:
    _run("""
import sys
import agent.compaction.attempt, agent.compaction.policy, agent.compaction.stubs, agent.compaction.guard
heavy = ("agent.compaction.context_compressor", "agent.conversation_compression", "agent.compaction.conversation_compression",
         "agent.compaction.summary", "utils")
assert not [name for name in heavy if name in sys.modules], [name for name in heavy if name in sys.modules]
from agent.compaction import _engine_bindings, _feasibility, _in_place, _scaffolding, _tail_limits
from agent.compaction import assembly, attempt, policy, session
assert policy.in_place_compaction is _in_place.in_place_compaction
assert policy.tail_soft_ceiling is _tail_limits.tail_soft_ceiling
assert policy.lean_trigger_limit is _tail_limits.lean_trigger_limit
assert session.finalize_context_engine_compression_notification is _engine_bindings.finalize_context_engine_compression_notification
assert attempt.revalidate_compression_feasibility is _feasibility.revalidate_compression_feasibility
assert assembly.is_user_role_scaffolding is _scaffolding.is_user_role_scaffolding
""")


_FOLDED = {"policy": ("_in_place", "_tail_limits"), "session": ("_engine_bindings",), "attempt": ("_feasibility",),
           "assembly": ("_scaffolding",)}
_SKIP_DIRS = {".git", ".venv", "node_modules", "__pycache__", "tests", "apps", "web"}


def _module_names(path: Path) -> set[str]:
    names = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return names


def test_no_caller_imports_a_folded_name_from_its_owner() -> None:
    """Also covers function-local imports, which the import cases above only reach when the function runs."""
    folded = {f"agent.compaction.{owner}": set().union(*(_module_names(REPO / "agent" / "compaction" / f"{new}.py")
                                                         for new in news))
              for owner, news in _FOLDED.items()}
    offenders = []
    for path in REPO.rglob("*.py"):
        rel = path.relative_to(REPO)
        if _SKIP_DIRS & set(rel.parts[:-1]):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module in folded and node.level == 0:
                offenders += [f"{rel}:{node.lineno} {alias.name}" for alias in node.names
                              if alias.name in folded[node.module]]
    assert not offenders, offenders
