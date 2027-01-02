"""Moving ``agent/conversation_compression.py`` into ``agent/compaction`` keeps pre-update processes working.

The module now lives at ``agent.compaction.conversation_compression``, a path no release or canary shipped. Every
release and canary imports the old name lazily from code it had already loaded, and pinned catalog plugins import
it too, so the generated shim at the old path must resolve without the compat finder and hand back the same
module object with every name they read. A process that loaded the old path before ``hermes update`` keeps that
module and its admission count for the shared compression executor; code loaded after the update must share
that cap instead of starting a second one. Each case runs in a fresh interpreter.
"""

from __future__ import annotations

import fnmatch
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
OLD = "agent.conversation_compression"
NEW = "agent.compaction.conversation_compression"

# Names pinned catalog plugins import through the old path (scripts/ci/catalog_core_imports).
CATALOG_NAMES = ("finalize_context_engine_compression_notification", "_raise_if_stale_attempt")
# Names releases and canaries import lazily through the old path.
RELEASE_NAMES = ("COMPACTION_STATUS", "check_compression_model_feasibility", "compress_context",
                 "context_engine_persistence", "context_engine_session_db", "_reset_read_dedup_caches",
                 "run_compress_context_with_progress_timeout", "compaction_status_kind")


def _run(code: str) -> None:
    proc = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=REPO, capture_output=True,
                          text=True, check=False, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_old_path_shim_resolves_without_the_compat_finder() -> None:
    _run(f"""
        import importlib, sys
        assert "hermes_agent.compat" not in sys.modules
        old = importlib.import_module({OLD!r})
        assert old is importlib.import_module({NEW!r})
        assert old.__name__ == {NEW!r}
        missing = [name for name in {CATALOG_NAMES + RELEASE_NAMES!r} if not hasattr(old, name)]
        assert not missing, missing
    """)


@pytest.mark.parametrize("name", CATALOG_NAMES + RELEASE_NAMES)
def test_from_imports_through_the_old_path_give_the_new_module_s_objects(name: str) -> None:
    _run(f"""
        from {OLD} import {name} as through_shim
        from {NEW} import {name} as direct
        assert through_shim is direct
    """)


def test_old_path_resolves_through_the_compat_finder_too() -> None:
    _run(f"""
        import importlib
        from hermes_agent.compat import install
        install()
        assert importlib.import_module({OLD!r}) is importlib.import_module({NEW!r})
    """)


def test_import_agent_compaction_stays_lazy() -> None:
    _run(f"""
        import sys
        import agent.compaction
        assert {OLD!r} not in sys.modules and {NEW!r} not in sys.modules
        assert "agent.context_compressor" not in sys.modules and "agent.compaction.context_compressor" not in sys.modules
    """)


@pytest.mark.parametrize("first", [OLD, NEW])
def test_fresh_process_owns_its_admission_slots(first: str) -> None:
    """Whichever path loads first, a fresh process counts admissions on the moved module itself."""
    _run(f"""
        import importlib
        importlib.import_module({first!r})
        new = importlib.import_module({NEW!r})
        assert new._PRIOR_ADMISSION_OWNER is None
        assert new._compress_admitted_count == 0
        assert new._try_admit_compression_job() is True
        assert new._compress_admitted_count == 1
        new._release_compression_admission()
        assert new._compress_admitted_count == 0
    """)


# Seeds a separate copy of the module under the old path, as a process that loaded it before the update holds
# it, then imports the new path the way code loaded after the update does.
_SEED = f"""
    import importlib, importlib.util, sys, types
    import agent.compaction

    def seed():
        spec = importlib.util.spec_from_file_location({OLD!r}, {NEW!r}.replace(".", "/") + ".py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[{OLD!r}] = module
        spec.loader.exec_module(module)
        return module
"""


def test_code_loaded_after_the_update_shares_the_pre_update_admission_cap() -> None:
    _run(_SEED + f"""
    prior = seed()
    assert prior._PRIOR_ADMISSION_OWNER is None  # the pre-update copy owns its own slots
    assert {NEW!r} not in sys.modules
    new = importlib.import_module({NEW!r})
    assert new is not prior and new._PRIOR_ADMISSION_OWNER is prior
    cap = prior._COMPRESS_EXECUTOR_MAX_WORKERS
    assert new._try_admit_compression_job() is True
    assert prior._compress_admitted_count == 1 and new._compress_admitted_count == 0
    for _ in range(cap - 1):
        assert prior._try_admit_compression_job() is True
    assert new._try_admit_compression_job() is False  # one cap across both copies
    assert prior._try_admit_compression_job() is False
    new._release_compression_admission(object())  # a future done-callback passes the future
    assert prior._compress_admitted_count == cap - 1
    assert new._try_admit_compression_job() is True
    for _ in range(cap):
        new._release_compression_admission()
    assert prior._compress_admitted_count == 0
    """)


def test_an_unfinished_shim_at_the_old_path_is_skipped() -> None:
    """A shim still executing is in ``sys.modules`` but owns nothing; the new module then keeps its own slots."""
    _run(f"""
    import importlib, sys, types
    import agent.compaction
    sys.modules[{OLD!r}] = types.ModuleType({OLD!r})
    new = importlib.import_module({NEW!r})
    assert new._PRIOR_ADMISSION_OWNER is None
    assert new._try_admit_compression_job() is True and new._compress_admitted_count == 1
    """)


def test_a_pre_update_module_without_callable_admission_is_ignored() -> None:
    _run(f"""
    import importlib, sys, types
    import agent.compaction
    impostor = types.ModuleType({OLD!r})
    impostor._try_admit_compression_job, impostor._release_compression_admission = None, "not callable"
    sys.modules[{OLD!r}] = impostor
    new = importlib.import_module({NEW!r})
    assert new._PRIOR_ADMISSION_OWNER is None
    assert new._try_admit_compression_job() is True and new._compress_admitted_count == 1
    """)


def test_pre_update_callers_keep_their_module_after_new_code_loads() -> None:
    """The cached old module stays what pre-update code reads; new callers get the moved module beside it."""
    _run(_SEED + f"""
    prior = seed()
    from agent.conversation_compression import finalize_context_engine_compression_notification as cached
    assert cached is prior.finalize_context_engine_compression_notification
    import agent.compaction.persistence.locks as locks
    new = locks._facade()
    assert new.__name__ == {NEW!r} and new is not prior
    assert sys.modules[{OLD!r}] is prior
    assert new._PRIOR_ADMISSION_OWNER is prior
    """)


# A process started before v1.1.2 had no agent.compaction package and holds its own orchestrator; v1.0.7's
# agent.context_engine is a flat module, so the moved module cannot load beside it. The stand-ins model that
# process: the held orchestrator records the context-engine notifications it finalizes.
_PRE_PACKAGE_PROCESS = f"""
    import importlib, sys, types
    import agent
    assert "agent.compaction" not in sys.modules
    flat = types.ModuleType("agent.context_engine")
    flat.CompactionProgressText = flat.automatic_compaction_status_message = flat.sanitize_memory_context = object
    assert not hasattr(flat, "__path__")
    sys.modules["agent.context_engine"] = flat
    finalized = []
    held = types.ModuleType({OLD!r})
    held.compress_context = lambda *a, **k: None
    held.finalize_context_engine_compression_notification = lambda agent, *, committed: finalized.append(committed)
    sys.modules[{OLD!r}] = held
    compressor = types.ModuleType("agent.context_compressor")
    compressor.ContextCompressor = type("ContextCompressor", (), {{}})
    compressor._DB_PERSISTED_MARKER = "_db_persisted"
    compressor._fresh_compaction_message_copy = dict
    sys.modules["agent.context_compressor"] = compressor
"""


def test_the_flat_context_engine_stand_in_breaks_a_fresh_load() -> None:
    """Control: without a held orchestrator the moved module loads fresh and fails on the flat module."""
    _run(f"""
    import importlib, sys, types
    import agent
    flat = types.ModuleType("agent.context_engine")
    flat.CompactionProgressText = flat.automatic_compaction_status_message = flat.sanitize_memory_context = object
    sys.modules["agent.context_engine"] = flat
    try:
        importlib.import_module({NEW!r})
    except ModuleNotFoundError as exc:
        assert "'agent.context_engine' is not a package" in str(exc), exc
    else:
        raise AssertionError("the moved module loaded beside a flat agent.context_engine")
    """)


def test_a_pre_package_process_gets_its_held_orchestrator_under_the_new_name() -> None:
    _run(_PRE_PACKAGE_PROCESS + f"""
    from {NEW} import finalize_context_engine_compression_notification as finalize
    assert finalize is held.finalize_context_engine_compression_notification
    assert sys.modules[{NEW!r}] is held
    from agent.compaction import conversation_compression
    assert conversation_compression is held
    """)


def test_manual_compress_runs_in_a_pre_package_process() -> None:
    """``/compress --preview`` and a lock-skipped ``/compress`` go through modes.manual, which imports the
    orchestrator by its new name; both finish and the skip is finalized on the held orchestrator."""
    _run(_PRE_PACKAGE_PROCESS + """
    from agent.compaction.modes.manual import compress_now, parse_compress_args
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i}"} for i in range(8)]
    stub = types.SimpleNamespace(_cached_system_prompt="", tools=None, context_compressor=None)
    preview = compress_now(stub, history, parse_compress_args("--preview"))
    assert preview.status == "preview" and preview.lines and finalized == []

    def skipped(*args, **kwargs):
        stub._compression_skipped_due_to_lock = "other-holder"
        return list(history), None

    stub._compress_context = skipped
    result = compress_now(stub, history, parse_compress_args("here 1"))
    assert result.status == "lock_skipped" and result.lock_holder == "other-holder"
    assert finalized == [False]
    """)


@pytest.mark.parametrize("held_kind", ["unfinished_shim", "owns_nothing"])
def test_a_held_module_that_owns_no_orchestrator_is_not_bound(held_kind: str) -> None:
    """A shim still forwarding (``__spec__._initializing``) or a module without ``compress_context`` is not
    an orchestrator the process held: the new name loads the moved module itself."""
    _run(f"""
    import importlib, importlib.machinery, sys, types
    import agent
    held = types.ModuleType({OLD!r})
    if {held_kind!r} == "unfinished_shim":
        held.compress_context = lambda *a, **k: None
        held.__spec__ = importlib.machinery.ModuleSpec({OLD!r}, None)
        held.__spec__._initializing = True
    sys.modules[{OLD!r}] = held
    new = importlib.import_module({NEW!r})
    assert new is not held and new.__name__ == {NEW!r}
    assert callable(new.compress_context)
    """)


def test_a_process_that_already_loaded_agent_compaction_is_not_rebound() -> None:
    """v1.1.2 and later had the package, so their cached ``agent.compaction`` runs no binding: the moved module
    loads fresh there and shares the held copy's admission slots instead."""
    _run(_SEED + f"""
    prior = seed()
    new = importlib.import_module({NEW!r})
    assert new is not prior and new._PRIOR_ADMISSION_OWNER is prior
    """)


def test_compat_tables_name_the_move() -> None:
    from hermes_agent.compat.moves import MOVES
    from hermes_agent.compat.required_names import REQUIRED_NAMES

    assert MOVES[OLD] == NEW
    assert REQUIRED_NAMES[OLD] == "module"
    assert not [old for old, new in MOVES.items() if new == OLD]


def test_moved_module_stays_in_the_turn_runtime_lint_scope() -> None:
    """Reflection lint judges a file by its first MOVES key, so the moved module keeps the old file's baseline."""
    from hermes_agent.compat.paths import original_path
    from scripts.blindfold_lint import TURN_RUNTIME

    path = "agent/compaction/conversation_compression.py"
    assert original_path(path) == "agent/conversation_compression.py"
    assert any(fnmatch.fnmatch(original_path(path), pattern) for pattern in TURN_RUNTIME)
