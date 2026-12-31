"""The ``agent.compaction.modes`` collapse keeps processes that started before ``hermes update`` working.

Four flat mode modules folded into ``modes.prepared``, ``modes.native`` (native Responses compaction plus the
Codex app-server route) and ``modes.manual``, paths no release or canary shipped. Each case runs in a fresh
interpreter: a process that outlived the update imports some old paths lazily from code it had already loaded,
so their shims must resolve without the compat finder, even while it still holds older copies of every module
the new ones depend on; the other old paths resolve through the finder. A process that loaded an old path
before the update keeps its pass slots, its log-once flag and the classes ``isinstance`` checks name, and code
loaded after the update must share them.
"""

from __future__ import annotations

import ast
import fnmatch
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
PREPARED = "agent.compaction.modes.prepared"
NATIVE = "agent.compaction.modes.native"
MANUAL = "agent.compaction.modes.manual"
NEW_MODULES = (PREPARED, NATIVE, MANUAL)

# Old paths a release or canary imports lazily (required_names.py): each has a generated shim.
SHIMMED = {
    "agent.compaction.conversation_compression_manual": MANUAL,
    "agent.compaction.native_compaction": NATIVE,
    "agent.compaction.prepared_compaction": PREPARED,
    "agent.conversation_compression_manual": MANUAL,
    "agent.native_compaction": NATIVE,
    "agent.prepared_compaction": PREPARED,
}

_MANUAL_NAMES = ("AGGRESSIVE_UNSUPPORTED", "CompressRequest", "CompressResult", "MIN_MESSAGES", "compress_now",
                 "estimate_request_tokens", "parse_compress_args", "render_compress_result")
_NATIVE_NAMES = ("_is_compaction_item", "apply_live_compaction_settings", "has_compaction_checkpoint",
                 "has_new_native_compaction_checkpoint", "is_codex_compaction_route", "is_native_compaction_rejection",
                 "merge_interim_reasoning_items", "native_compaction_context_management", "native_compaction_enabled",
                 "native_compaction_settings", "prune_pre_checkpoint_items", "resolve_native_compaction_capabilities",
                 "wrap_compress_with_native_manual")
_PREPARED_NAMES = ("PreparedCompaction", "PreparedSummary", "adopt", "defer_for_running_prepared", "forget_for_agent",
                   "forget_saved", "hand_over", "has_deferred_prepared_guard", "maybe_prepare", "note_output_reserve",
                   "release_for_agent", "revalidate_for_agent", "save_for_agent")
_CODEX_NAMES = ("_codex_compaction_cooldown_remaining", "_compress_context_via_codex_app_server",
                "_record_codex_compaction_failure")
# Every name a release or canary (v0.21.6 onward) imports through those paths, at module level or inside a function.
RELEASE_NAMES = {
    "agent.compaction.conversation_compression_manual": _MANUAL_NAMES,
    "agent.compaction.native_compaction": _NATIVE_NAMES,
    "agent.compaction.prepared_compaction": _PREPARED_NAMES,
    "agent.conversation_compression_manual": _MANUAL_NAMES,
    "agent.native_compaction": _NATIVE_NAMES,
    "agent.prepared_compaction": _PREPARED_NAMES,
    "agent.compaction.conversation_compression_codex": _CODEX_NAMES,
    "agent.conversation_compression_codex": _CODEX_NAMES,
}

# Old paths no release imports lazily: the compat finder (moves.py) covers them.
FINDER_ONLY = {
    "agent.compaction.conversation_compression_codex": NATIVE,
    "agent.conversation_compression_codex": NATIVE,
}

_OLD_PATH = re.compile(
    r"agent[./]compaction[./](prepared_compaction|native_compaction|conversation_compression_codex"
    r"|conversation_compression_manual)\b"
    r"|from agent\.compaction import [^\n]*\b(prepared_compaction|native_compaction|conversation_compression_codex"
    r"|conversation_compression_manual)\b"
)


def _run(code: str) -> None:
    proc = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=REPO, capture_output=True,
                          text=True, check=False, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def _source(module: str) -> ast.Module:
    return ast.parse((REPO / (module.replace(".", "/") + ".py")).read_text(encoding="utf-8"))


def _is_module(name: str) -> bool:
    path = REPO / name.replace(".", "/")
    return path.with_suffix(".py").is_file() or (path / "__init__.py").is_file()


def _first_party_dependencies() -> list[str]:
    """Every first-party module the new modules import anywhere in their source (function-local included)."""
    found: set[str] = set()
    for module in NEW_MODULES:
        for node in ast.walk(_source(module)):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            found.update(n for n in names if n.split(".")[0] not in sys.stdlib_module_names and _is_module(n))
    packages = {"agent", "agent.compaction", "agent.compaction.modes"}
    return sorted(found - packages - set(NEW_MODULES))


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
    stale = _first_party_dependencies()
    assert {"agent.compaction.conversation_compression", "agent.model_metadata", "session_rules.checkpoints",
            "persistence.core.errors", "agent.compaction.persistence.locks"} <= set(stale)
    _run(f"""
        import importlib, sys, types
        import agent, agent.compaction
        for name in {stale!r}:
            sys.modules[name] = types.ModuleType(name)
        old = importlib.import_module({old!r})
        assert old is importlib.import_module({SHIMMED[old]!r})
        reexported = {{"has_compaction_checkpoint", "_is_compaction_item"}}  # read from their owner on first use
        missing = [name for name in {RELEASE_NAMES[old]!r} if name not in reexported and getattr(old, name, None) is None]
        assert not missing, missing
    """)


@pytest.mark.parametrize(("old", "new"), sorted(FINDER_ONLY.items()))
def test_unshimmed_old_path_resolves_through_the_compat_finder(old: str, new: str) -> None:
    _run(f"""
        import importlib, importlib.util
        from pathlib import Path
        assert importlib.util.find_spec({new!r}) is not None
        assert not Path({old!r}.replace(".", "/") + ".py").exists()
        from hermes_agent.compat import install
        install()
        old = importlib.import_module({old!r})
        assert old is importlib.import_module({new!r})
        missing = [name for name in {RELEASE_NAMES[old]!r} if not hasattr(old, name)]
        assert not missing, missing
    """)


def test_moves_point_every_old_mode_path_straight_at_a_new_module() -> None:
    from hermes_agent.compat.moves import MOVES

    for old, new in {**SHIMMED, **FINDER_ONLY}.items():
        assert MOVES[old] == new, old
    assert not [old for old, new in MOVES.items() if _OLD_PATH.fullmatch(new)]


def test_new_modules_import_nothing_first_party_at_module_level() -> None:
    for module in NEW_MODULES:
        eager = []
        for node in _source(module).body:
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            if any(name != "__future__" and name.split(".")[0] not in sys.stdlib_module_names for name in names):
                eager.append(ast.unparse(node))
        assert not eager, (module, eager)


def test_import_agent_compaction_modes_stays_isolated_from_the_orchestrators() -> None:
    _run(f"""
        import sys
        import agent.compaction
        import agent.compaction.modes
        assert "agent.compaction.context_compressor" not in sys.modules
        assert "agent.conversation_compression" not in sys.modules
        assert "agent.compaction.conversation_compression" not in sys.modules
        assert not [name for name in sys.modules if name.startswith("agent.compaction.modes.")]
        before = set(sys.modules)
        import {PREPARED}, {NATIVE}, {MANUAL}
        first_party = ("agent", "gateway", "hermes_cli", "tools", "persistence", "session_rules", "utils")
        added = sorted(name for name in set(sys.modules) - before if name.split(".")[0] in first_party)
        assert added == {sorted(NEW_MODULES)!r}, added
    """)


# Seeds a separate copy of the new module's code under an old path, as a process that loaded that path before
# the update holds it, then imports the new path the way code loaded after the update does.
_SEED = """
    import importlib, importlib.util, sys, types
    import agent.compaction.modes

    def seed(old, new):
        spec = importlib.util.spec_from_file_location(old, new.replace(".", "/") + ".py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[old] = module
        spec.loader.exec_module(module)
        return module
"""


@pytest.mark.parametrize("revision,old", [
    ("v1.1.2", "agent.compaction.prepared_compaction"),
    ("5b2b57121", PREPARED),
])
@pytest.mark.parametrize("action", ["compress", "handover", "delete", "reset", "close", "evict"])
def test_gateway_loaded_after_update_with_cached_prepared(tmp_path, revision, old, action):
    # A source-only runner can stage the same git-show files before copying the checkout.
    path = REPO / f".prepared-{revision}.py"
    if not path.exists():
        path = tmp_path / "prepared.py"
        with path.open("wb") as out:
            try:
                found = not subprocess.run(["git", "show", f"{revision}:{old.replace('.', '/')}.py"],
                                           cwd=REPO, stdout=out, timeout=10, check=False).returncode
            except subprocess.TimeoutExpired:  # a partial clone asks the network for old contents
                found = False
        if not found:
            pytest.skip(f"checkout lacks {revision}")
    _run(f"""
        import asyncio, importlib, importlib.util, sys, types
        from pathlib import Path
        import agent.compaction.modes
        spec = importlib.util.spec_from_file_location({old!r}, {str(path)!r})
        prior = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = prior
        spec.loader.exec_module(prior)
        current = importlib.import_module({PREPARED!r})
        from tests.agent.test_prepared_compaction import _compressor, _messages, _summary_row
        live, detached = _compressor(), _compressor()
        state = live.prepared_compaction = prior.PreparedCompaction()
        source = types.SimpleNamespace(context_compressor=live, session_id="S1")
        target = types.SimpleNamespace(context_compressor=detached)
        if {action!r} == "compress":
            from gateway.session_mutation_compress import _adopt_resident_prepared_summary
            desktop = _compressor(enabled=False)
            _adopt_resident_prepared_summary(source, desktop, "S1", None)
            assert _summary_row(desktop.compress(_messages(30), current_tokens=21000, force=True))
        elif {action!r} == "handover":
            current.hand_over(source, target)
            assert detached.prepared_compaction is state
            current.hand_over(None, source)
        elif {action!r} in ("close", "evict"):
            # Its finished summary is still saved for the chat's next agent, and its running pass cancelled.
            from unittest.mock import MagicMock, patch
            from run_agent import AIAgent
            source = MagicMock(context_compressor=live, session_id="S1")
            release = current.release_for_agent if {action!r} == "close" else AIAgent.release_clients
            window = ("S1", 1, 2, (("user", None, "x"), ("assistant", None, "y")))
            state._entry = prior.PreparedSummary(*window, summary="s", body="b")
            with patch.object(live, "_durable_write", return_value=True) as write:
                release(source)
                (_, _, saved), _ = write.call_args
                assert saved[current.SAVED_SUMMARY_KEY]["summary"] == "s"
            running = state._pending = prior._PendingPass(prior._Window(*window))
            release(source)
            assert running.cancelled.is_set() and state._pending is None
            current.stop_checkpoint_for_agent(source)
        elif {action!r} == "reset":
            from unittest.mock import patch
            with patch.object(live, "_durable_write") as write:
                current.forget_for_agent(source)
                write.assert_called_once_with("patch_session_model_config", "prepared summary",
                                              {{current.SAVED_SUMMARY_KEY: None}})
        else:
            import pytest
            from tests.gateway.test_local_closed_retirement import _owner, _create
            from gateway.session_mutations import retire_live_sessions
            async def retire():
                with pytest.MonkeyPatch.context() as patch:
                    _, authority, store = await _owner(Path({str(tmp_path)!r}), patch)
                    try:
                        ref = _create(authority)
                        retire_live_sessions(authority, [ref.session_id])
                        assert ref.session_id not in authority.sessions
                    finally:
                        store.close()
            asyncio.run(retire())
    """)


@pytest.mark.parametrize("old", ["agent.prepared_compaction", "agent.compaction.prepared_compaction"])
def test_prepared_reuses_the_pass_slots_and_classes_of_a_pre_update_copy(old: str) -> None:
    _run(_SEED + f"""
    prior = seed({old!r}, {PREPARED!r})
    assert {PREPARED!r} not in sys.modules
    new = importlib.import_module({PREPARED!r})
    assert new is not prior
    assert new._slots is prior._slots
    assert new._sessions is prior._sessions and new._handoffs is prior._handoffs
    assert new.PreparedCompaction is prior.PreparedCompaction
    assert new._PendingPass is prior._PendingPass
    assert isinstance(prior.PreparedCompaction(), new.PreparedCompaction)
    window = new._Window("S", 1, 3, ())
    assert isinstance(prior._PendingPass(window), new._PendingPass)
    """)


def test_prepared_skips_an_unfinished_shim_and_takes_the_real_pre_update_module_behind_it() -> None:
    """A shim still executing is in ``sys.modules`` but owns nothing; the real flat copy behind it wins."""
    _run(_SEED + f"""
    flat = seed("agent.prepared_compaction", {PREPARED!r})
    sys.modules["agent.compaction.prepared_compaction"] = types.ModuleType("agent.compaction.prepared_compaction")
    new = importlib.import_module({PREPARED!r})
    assert new._slots is flat._slots
    assert new.PreparedCompaction is flat.PreparedCompaction and new._PendingPass is flat._PendingPass
    """)


def test_prepared_takes_state_from_the_newest_pre_update_path_that_owns_it() -> None:
    _run(_SEED + f"""
    flat = seed("agent.prepared_compaction", {PREPARED!r})
    del sys.modules["agent.prepared_compaction"]
    canary = seed("agent.compaction.prepared_compaction", {PREPARED!r})
    sys.modules["agent.prepared_compaction"] = flat
    assert canary._slots is not flat._slots
    new = importlib.import_module({PREPARED!r})
    assert new._slots is canary._slots and new.PreparedCompaction is canary.PreparedCompaction
    """)


def test_prepared_ignores_a_pre_update_attribute_of_the_wrong_kind() -> None:
    _run(f"""
    import importlib, sys, types
    import agent.compaction.modes
    impostor = types.ModuleType("agent.prepared_compaction")
    impostor._slots, impostor.PreparedCompaction, impostor._PendingPass = object(), "not a class", None
    sys.modules["agent.prepared_compaction"] = impostor
    new = importlib.import_module({PREPARED!r})
    import threading
    assert isinstance(new._slots, threading.BoundedSemaphore) and new._slots is not impostor._slots
    assert isinstance(new.PreparedCompaction, type) and new.PreparedCompaction.__module__ == {PREPARED!r}
    assert isinstance(new._PendingPass, type) and new._PendingPass.__module__ == {PREPARED!r}
    """)


def test_fresh_process_builds_its_own_state() -> None:
    _run(f"""
    import importlib, sys, threading
    new = importlib.import_module({PREPARED!r})
    assert isinstance(new._slots, threading.BoundedSemaphore)
    assert new.PreparedCompaction.__module__ == new._PendingPass.__module__ == {PREPARED!r}
    assert importlib.import_module({NATIVE!r})._checkpoint_suppression_logged is False
    """)


@pytest.mark.parametrize("old", ["agent.native_compaction", "agent.compaction.native_compaction"])
def test_native_keeps_the_once_per_process_checkpoint_warning_across_the_update(old: str) -> None:
    _run(_SEED + f"""
    prior = seed({old!r}, {NATIVE!r})
    prior._checkpoint_suppression_logged = True
    new = importlib.import_module({NATIVE!r})
    assert new._checkpoint_suppression_logged is True
    """)


def test_native_reexports_resolve_to_their_owner_and_unknown_names_still_raise() -> None:
    _run(f"""
    import importlib
    native = importlib.import_module({NATIVE!r})
    from session_rules import checkpoints
    assert native.has_compaction_checkpoint is checkpoints.has_compaction_checkpoint
    assert native.is_usable_checkpoint is checkpoints.is_usable_checkpoint
    assert native._is_compaction_item is checkpoints.is_compaction_item
    try:
        native.no_such_name
    except AttributeError as exc:
        assert "no_such_name" in str(exc)
    else:
        raise AssertionError("unknown attribute resolved")
    """)


def test_codex_route_keeps_the_facade_logger_name() -> None:
    import logging

    from agent.compaction.modes import native

    assert native._codex_logger is logging.getLogger("agent.compaction.conversation_compression")
    assert native.logger.name == NATIVE


def test_native_timing_item_fallback_matches_the_adapter() -> None:
    from agent import codex_responses_adapter
    from agent.compaction.modes import native

    assert native._TIMING_ITEM_TYPES == codex_responses_adapter._TIMING_ITEM_TYPES


def test_native_merge_works_beside_an_adapter_from_before_the_timing_items() -> None:
    """A v1.0.5 process's turn_truncation reaches ``merge_interim_reasoning_items`` through the flat shim while
    it holds an adapter without ``_TIMING_ITEM_TYPES``."""
    _run("""
    import importlib, sys, types
    sys.modules["agent.codex_responses_adapter"] = types.ModuleType("agent.codex_responses_adapter")
    import agent
    agent.codex_responses_adapter = sys.modules["agent.codex_responses_adapter"]
    old = importlib.import_module("agent.native_compaction")
    deadline = {"type": "reasoning_deadline", "id": "d1", "deadline": "24h"}
    cp = {"type": "compaction", "encrypted_content": "x"}
    assert old.merge_interim_reasoning_items([cp, deadline], [{"type": "reasoning", "id": "r"}]) == [
        cp, deadline, {"type": "reasoning", "id": "r"}]
    """)


def test_saved_summary_key_matches_the_storage_vocabulary() -> None:
    from agent.compaction.modes import prepared
    from persistence.workers.vocabulary import PREPARED_SUMMARY_MODEL_CONFIG_KEY

    assert prepared.SAVED_SUMMARY_KEY == PREPARED_SUMMARY_MODEL_CONFIG_KEY


def test_folded_modules_stay_in_their_lint_scopes() -> None:
    """Reflection lint judges a file by its first MOVES key: native (with the Codex route folded in) and manual
    stay in the turn-runtime scope the Codex and manual modules had."""
    from hermes_agent.compat.paths import original_path
    from scripts.blindfold_lint import TURN_RUNTIME

    for path in ("agent/compaction/modes/native.py", "agent/compaction/modes/manual.py"):
        assert any(fnmatch.fnmatch(original_path(path), pattern) for pattern in TURN_RUNTIME), path


def test_no_caller_names_a_folded_mode_module() -> None:
    # The new modules name their earlier paths on purpose: they take state over from a pre-update copy.
    exempt = {Path(__file__).resolve(), *((REPO / (m.replace(".", "/") + ".py")).resolve() for m in NEW_MODULES)}
    paths = [REPO / "run_agent.py"]
    for top in ("agent", "gateway", "tui_gateway", "hermes_cli", "acp_adapter", "cron", "tools", "persistence",
                "plugins", "scripts", "tests"):
        paths.extend((REPO / top).rglob("*.py"))
    shim = "Generated by scripts/move/generate_shims.py"
    offenders = []
    for path in paths:
        if path.resolve() in exempt:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if shim not in text and _OLD_PATH.search(text):
            offenders.append(str(path.relative_to(REPO)))
    assert not offenders
