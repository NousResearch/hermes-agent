"""The ``agent.compaction.persistence`` collapse keeps processes that started before ``hermes update`` working.

Ten persistence and locking modules folded into ``store``, ``locks`` and ``recovery``, paths no release or
canary shipped. Each case runs in a fresh interpreter: a process that outlived the update imports some old
paths lazily from code it had already loaded, so their shims must resolve without the compat finder, even
while it still holds older copies of every module the new ones depend on. A process that had already
loaded an old module keeps its process-wide state (context variables, the attestation table, the timeout
pool) and class identities: the new modules adopt them instead of starting a second copy.
"""

from __future__ import annotations

import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
STORE = "agent.compaction.persistence.store"
LOCKS = "agent.compaction.persistence.locks"
RECOVERY = "agent.compaction.persistence.recovery"
NEW_MODULES = (STORE, LOCKS, RECOVERY)

# Old paths a release or canary imports lazily (required_names.py): each has a generated shim.
SHIMMED = {
    "agent.compaction.compression_lock_attestation": LOCKS,
    "agent.compaction.conversation_compression_archive": STORE,
    "agent.compaction.conversation_compression_checkpoint": STORE,
    "agent.compaction.conversation_compression_deadline": LOCKS,
    "agent.compaction.conversation_compression_store": STORE,
    "agent.compaction.conversation_compression_watermark": STORE,
    "agent.compression_lock_attestation": LOCKS,
    "agent.conversation_compression_archive": STORE,
    "agent.conversation_compression_checkpoint": STORE,
    "agent.conversation_compression_deadline": LOCKS,
    "agent.conversation_compression_store": STORE,
    "agent.conversation_compression_watermark": STORE,
}

_ARCHIVE = ("ABSORBED_ROW_IDS", "_positive_id", "commit_compaction", "coverage_for_commit", "held_message",
            "post_commit_annotations")
# Re-exported from session_rules.turns through a lazy module ``__getattr__`` (v0.21.6..v0.23.2 import them).
_ARCHIVE_MARKERS = ("MERGED_DURABLE_ROWS", "OWN_ROW", "RETIRED_DURABLE_ROWS", "RETIRED_ROW", "UNNAMED_DURABLE_ROWS")
_CHECKPOINT = ("_checkpoint_blocked", "_prune_would_have_run", "_record_checkpoint_gate_suppression",
               "_refuse_checkpoint_required_on_codex_app_server",
               "_warn_checkpoint_required_without_capable_provider", "checkpoint_required_from_config")
_DEADLINE = ("compression_deadline_scope", "effective_ceiling", "request_exceeds_model_window",
             "resolve_context_compression_hard_ceiling")
# Every name a release or canary (v0.21.6 onward) imports through those paths inside a function. Names an
# earlier release retired before main (``RetainedTail``, ``prepare_rotation_tail``, ...) are not here: main
# did not export them either.
RELEASE_NAMES = {
    "agent.compaction.compression_lock_attestation": ("deferred_session",),
    "agent.compaction.conversation_compression_archive": _ARCHIVE,
    "agent.compaction.conversation_compression_checkpoint": _CHECKPOINT,
    "agent.compaction.conversation_compression_deadline": (*_DEADLINE, "request_fits_with_output_reserve"),
    "agent.compaction.conversation_compression_store": ("_rollback_durable_cooldown",),
    "agent.compaction.conversation_compression_watermark": ("held_archive_watermark", "held_watermark"),
    "agent.compression_lock_attestation": ("deferred_session",),
    "agent.conversation_compression_archive": (*_ARCHIVE, *_ARCHIVE_MARKERS),
    "agent.conversation_compression_checkpoint": _CHECKPOINT,
    "agent.conversation_compression_deadline": _DEADLINE,
    "agent.conversation_compression_store": (),
    "agent.conversation_compression_watermark": ("held_archive_watermark", "held_watermark"),
}

# Old paths no release imports lazily: the compat finder (moves.py) covers them.
FINDER_ONLY = {
    "agent.compaction.conversation_compression_fence": LOCKS,
    "agent.compaction.conversation_compression_lease": LOCKS,
    "agent.compaction.conversation_compression_timeout": LOCKS,
    "agent.compaction.conversation_compression_recovery": RECOVERY,
}

_STEMS = ("conversation_compression_(?:store|archive|checkpoint|watermark|lease|fence|deadline|timeout|recovery)"
          "|compression_lock_attestation")
_OLD_PATH = re.compile(rf"agent[./]compaction[./](?:{_STEMS})\b")

# Process-wide state and checked classes each old path owned, which the new module adopts.
SHARED_STATE = {
    LOCKS: {
        ("agent.compaction.compression_lock_attestation", "agent.compression_lock_attestation"): (
            "deferred_session", "_IN_PLACE_FENCED", "DeferredSession", "LeaseBound",
        ),
        ("agent.compaction.conversation_compression_deadline", "agent.conversation_compression_deadline"): (
            "_fence_clock", "CompressionClock",
        ),
        ("agent.compaction.conversation_compression_fence",): ("CompressionCommitFence",),
        ("agent.compaction.conversation_compression_timeout",): (
            "_compress_timeout_executor_lock", "_compress_timeout_executor",
        ),
    },
    STORE: {
        ("agent.compaction.conversation_compression_checkpoint", "agent.conversation_compression_checkpoint"): (
            "_checkpoint_gate_warned",
        ),
    },
}
_SHARED_CASES = [(new, old, names) for new, groups in SHARED_STATE.items()
                 for paths, names in groups.items() for old in paths]


def _run(code: str) -> str:
    proc = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=REPO, capture_output=True,
                          text=True, check=False, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout


# Installed in a child interpreter: every first-party module outside ``allowed`` resolves to ``make(name)``
# (an empty stand-in, or a raise), so the test observes what an import actually loads, not its source.
_HOOK = """
import importlib.abc, importlib.machinery, sys, types
from pathlib import Path

def install_hook(allowed, make, exact=()):
    first_party = {p.stem for p in Path.cwd().iterdir() if p.suffix == ".py" or (p / "__init__.py").is_file()}

    class Loader(importlib.abc.Loader):
        def create_module(self, spec):
            return make(spec.name)

        def exec_module(self, module):
            pass

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] not in first_party or name in exact or any(
                    name == a or name.startswith(a + ".") for a in allowed):
                return None
            path = Path(*name.split("."))
            if not (path.with_suffix(".py").is_file() or (path / "__init__.py").is_file()):
                return None  # an attribute ``from pkg import name`` probes, not a module
            return importlib.machinery.ModuleSpec(name, Loader(), is_package=True)

    finder = Finder()
    sys.meta_path.insert(0, finder)
    return finder
"""


@pytest.mark.parametrize(("old", "new"), sorted(SHIMMED.items()))
def test_lazily_imported_old_path_shim_resolves_without_the_compat_finder(old: str, new: str) -> None:
    _run(f"""
        import importlib, sys
        assert "hermes_agent.compat" not in sys.modules
        old = importlib.import_module({old!r})
        assert old is importlib.import_module({new!r})
        missing = [name for name in {RELEASE_NAMES[old]!r} if not hasattr(old, name)]
        assert not missing, missing
    """)


@pytest.mark.parametrize("old", sorted(SHIMMED))
def test_old_path_shim_loads_beside_a_pre_update_process_s_stale_modules(old: str) -> None:
    """A pre-update process holds older copies of the modules the new ones import (here: empty ones, the
    worst case): importing an old path through its shim must not read a single name from them."""
    names = [name for name in RELEASE_NAMES[old] if name not in _ARCHIVE_MARKERS]
    parents = [old.rsplit(".", i)[0] for i in range(old.count(".") + 1)]
    _run(_HOOK + textwrap.dedent(f"""
        import importlib, sys, types
        import agent, agent.compaction
        stale = []
        def empty(name):
            stale.append(name)
            return types.ModuleType(name)
        finder = install_hook(("hermes_agent", "agent.compaction.persistence"), empty, exact={parents!r})
        for name in list(sys.modules):  # already loaded at start: stale as well
            if name not in ("agent", "agent.compaction") and finder.find_spec(name) is not None:
                sys.modules[name] = empty(name)
        old = importlib.import_module({old!r})
        missing = [name for name in {names!r} if getattr(old, name, None) is None]
        assert not missing, missing
    """))


@pytest.mark.parametrize(("old", "new"), sorted(FINDER_ONLY.items()))
def test_unshimmed_old_path_resolves_through_the_compat_finder(old: str, new: str) -> None:
    _run(f"""
        import importlib, importlib.util
        from pathlib import Path
        assert importlib.util.find_spec({new!r}) is not None
        assert not Path({old!r}.replace(".", "/") + ".py").exists()
        from hermes_agent.compat import install
        install()
        assert importlib.import_module({old!r}) is importlib.import_module({new!r})
    """)


@pytest.mark.parametrize(("new", "old", "names"), _SHARED_CASES)
def test_new_module_adopts_the_state_of_an_old_module_a_pre_update_process_loaded(new, old, names) -> None:
    """The pre-update process loaded ``old`` (a full copy of the module, standing in for the old source)
    before the update; the new module then loaded through a post-update caller adopts every object."""
    _run(f"""
        import concurrent.futures, importlib, importlib.util, sys
        import agent, agent.compaction
        path = importlib.util.find_spec({new!r}).origin
        spec = importlib.util.spec_from_file_location({old!r}, path)
        old = importlib.util.module_from_spec(spec)
        sys.modules[{old!r}] = old
        spec.loader.exec_module(old)
        if "_compress_timeout_executor" in {names!r}:
            old._compress_timeout_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        new = importlib.import_module({new!r})
        assert new is not old
        for name in {names!r}:
            assert new.__dict__[name] is old.__dict__[name], name
    """)


def test_a_forwarding_shim_still_executing_is_skipped_for_the_real_old_module_behind_it() -> None:
    """A shim that is importing the new module sits in ``sys.modules`` without the state; the new module
    must adopt the state from the real old module listed after it, never stop at the empty shim."""
    _run(f"""
        import importlib, importlib.util, sys, types
        import agent, agent.compaction
        path = importlib.util.find_spec({LOCKS!r}).origin
        spec = importlib.util.spec_from_file_location("agent.compression_lock_attestation", path)
        owner = importlib.util.module_from_spec(spec)
        sys.modules["agent.compression_lock_attestation"] = owner
        spec.loader.exec_module(owner)
        sys.modules["agent.compaction.compression_lock_attestation"] = types.ModuleType("shim")
        new = importlib.import_module({LOCKS!r})
        assert new.deferred_session is owner.deferred_session
        assert new._IN_PLACE_FENCED is owner._IN_PLACE_FENCED
        assert new.LeaseBound is owner.LeaseBound
    """)


def test_old_and_new_imports_share_attestation_deferral_fence_and_clock_state() -> None:
    """Behaviour across the split: a holder attested, a deferred send published, a fence and a clock built
    through the old modules are seen by the new module (and the reverse), the way a gateway that started
    before the update and a turn helper loaded after it meet."""
    _run(f"""
        import contextlib, importlib, importlib.util, sys
        import agent, agent.compaction
        path = importlib.util.find_spec({LOCKS!r}).origin

        def load(name):
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            return module

        attestation = load("agent.compaction.compression_lock_attestation")
        deadline = load("agent.compaction.conversation_compression_deadline")
        fence_mod = load("agent.compaction.conversation_compression_fence")
        new = importlib.import_module({LOCKS!r})

        attestation.attest_in_place_fenced("holder-old", attestation.lease_bound(300.0))
        assert new.is_in_place_fenced("holder-old")
        new.attest_in_place_fenced("holder-new", new.lease_bound(300.0))
        assert attestation.is_in_place_fenced("holder-new")
        new.withdraw("holder-old")
        assert not attestation.is_in_place_fenced("holder-old")

        session = attestation.DeferredSession("sid", "holder", lambda: True)
        token = attestation.deferred_session.set(session)
        try:
            assert new.deferred_session.get() is session
            assert isinstance(session, new.DeferredSession)
        finally:
            attestation.deferred_session.reset(token)

        old_fence = fence_mod.CompressionCommitFence(total_ceiling_seconds=60)
        assert isinstance(old_fence, new.CompressionCommitFence)
        clock = deadline.CompressionClock(lambda: 0.0)
        with clock.bind():
            assert new._fence_clock.get() is clock
        assert isinstance(clock, new.CompressionClock)
    """)


def test_moves_point_every_old_path_straight_at_a_new_module() -> None:
    from hermes_agent.compat.moves import MOVES

    for old, new in {**SHIMMED, **FINDER_ONLY}.items():
        assert MOVES[old] == new, old
    assert not [old for old, new in MOVES.items() if _OLD_PATH.fullmatch(new)]


def test_required_names_cover_every_shimmed_old_path() -> None:
    from hermes_agent.compat.required_names import REQUIRED_NAMES

    assert {old for old in SHIMMED if REQUIRED_NAMES.get(old) != "module"} == set()
    assert not [old for old in FINDER_ONLY if old in REQUIRED_NAMES]


def test_new_modules_load_without_importing_anything_first_party() -> None:
    """Loading the three modules touches no first-party module: an import of one raises."""
    _run(_HOOK + textwrap.dedent(f"""
        import importlib
        import agent, agent.compaction
        def reject(name):
            raise ImportError(f"loading the persistence modules imported {{name}}")
        install_hook(("agent.compaction.persistence",), reject)
        for name in {NEW_MODULES!r}:
            importlib.import_module(name)
    """))


def test_import_agent_compaction_persistence_stays_isolated_from_the_orchestrators() -> None:
    _run(f"""
        import sys
        import agent.compaction
        import agent.compaction.persistence
        assert "agent.compaction.context_compressor" not in sys.modules
        assert "agent.conversation_compression" not in sys.modules
        assert "agent.compaction.conversation_compression" not in sys.modules
        assert not [name for name in sys.modules if name.startswith("agent.compaction.persistence.")]
        before = set(sys.modules)
        import {STORE}, {LOCKS}, {RECOVERY}
        first_party = ("agent", "gateway", "hermes_cli", "tools", "persistence", "session_rules")
        added = sorted(name for name in set(sys.modules) - before if name.split(".")[0] in first_party)
        assert added == {sorted(NEW_MODULES)!r}, added
    """)
