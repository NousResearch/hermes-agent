"""``agent.context_compressor`` moved to ``agent.compaction.context_compressor``, a path no release or canary shipped.

Every release imports the flat path inside functions after its updater swapped the checkout, and pinned catalog
plugins import it (``ContextCompressor`` subclasses, summary helpers). Each case runs in a fresh interpreter: the
generated shim must resolve without the compat finder installed, hand back the moved module object with every
name those callers use, and leave ``import agent.compaction`` lazy. A process that loaded the flat module before
the update keeps its compressors and summary-route pin, and code loaded after the update must share them: through
``agent.compaction`` binding the held module when the package loads fresh (releases before v1.1.2, whose cached
dependencies the moved file cannot load beside), else through the moved module reusing the held class and pin.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
OLD = "agent.context_compressor"
NEW = "agent.compaction.context_compressor"

# What pinned catalog plugins import from the flat path (scripts/ci/catalog_core_imports index).
CATALOG_NAMES = (
    "ContextCompressor", "HISTORICAL_TASK_HEADING", "MODEL_ONLY_DISPLAY_METADATA_KEY", "_MERGED_PRIOR_CONTEXT_HEADER",
    "_MERGED_SUMMARY_DELIMITER", "_SYNTHETIC_USER_ROW_PREFIXES", "_collect_ghosted_skill_names",
    "_extract_pruned_skill_names", "_model_threshold_key_rank", "_redact_compaction_text",
    "_reinject_pruned_skill_markers", "_summarize_tool_result", "is_compaction_summary_message",
    "resolve_model_threshold", "split_user_originated_turn",
)
# Names releases v0.21.6..v1.1.2 import from the flat path inside functions, which main still defines.
RELEASE_NAMES = (
    "COMPRESSED_SUMMARY_METADATA_KEY", "COMPRESSION_CONTINUATION_USER_CONTENT", "DETERMINISTIC_SUMMARY_ROUTE",
    "LEGACY_SUMMARY_PREFIX", "SUMMARY_PREFIX", "StaleHeldHistory", "_DB_PERSISTED_MARKER", "_HandoffScan",
    "evict_stale_outbound_tool_images", "is_user_originated_turn", "outbound_retired_image_ids",
    "pin_summary_route", "salvage_grown_transcript", "stamp_db_persisted_markers", "take_deterministic_summary_pin",
    "user_originated_turn_view",
)


def _run(code: str) -> None:
    proc = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=REPO, capture_output=True,
                          text=True, check=False, timeout=180)
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.parametrize("statement", [f"import {OLD} as old", "from agent import context_compressor as old"])
def test_flat_path_shim_resolves_without_the_compat_finder(statement: str) -> None:
    _run(f"""
        import importlib, sys
        assert "hermes_agent.compat" not in sys.modules
        {statement}
        new = importlib.import_module({NEW!r})
        assert old is new and sys.modules[{OLD!r}] is new
        missing = [name for name in {CATALOG_NAMES + RELEASE_NAMES!r} if not hasattr(old, name)]
        assert not missing, missing
    """)


def test_catalog_plugin_imports_resolve_through_the_flat_path() -> None:
    names = ", ".join(CATALOG_NAMES)
    _run(f"""
        from {OLD} import {names}
        from {NEW} import ContextCompressor as moved
        from session_rules.turns import MODEL_ONLY_DISPLAY_METADATA_KEY as key, split_user_originated_turn as split
        assert ContextCompressor is moved and ContextCompressor.__module__ == {NEW!r}
        assert MODEL_ONLY_DISPLAY_METADATA_KEY is key and split_user_originated_turn is split

        class PluginEngine(ContextCompressor):  # catalog context engines subclass the stock compressor
            pass

        assert issubclass(PluginEngine, moved)
    """)


def test_flat_path_loads_by_file_path_with_the_moved_names() -> None:
    """A loader that runs the old file by path (``spec_from_file_location``) gets the moved module's names."""
    _run(f"""
        import importlib.util
        spec = importlib.util.spec_from_file_location("legacy_cc", "agent/context_compressor.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        import {NEW} as new
        assert module.ContextCompressor is new.ContextCompressor
        assert module._summarize_tool_result is new._summarize_tool_result
    """)


def test_import_agent_compaction_stays_lazy() -> None:
    _run(f"""
        import sys
        import agent.compaction
        assert {NEW!r} not in sys.modules and {OLD!r} not in sys.modules
        agent.compaction.CompactionPolicy
        agent.compaction.classify_row
        assert {NEW!r} not in sys.modules and {OLD!r} not in sys.modules
    """)


def test_moves_and_required_names_cover_the_flat_path() -> None:
    from hermes_agent.compat.moves import MOVES
    from hermes_agent.compat.required_names import REQUIRED_NAMES

    assert MOVES[OLD] == NEW
    assert REQUIRED_NAMES[OLD] == "module"
    assert OLD not in MOVES.values()


def test_logger_keeps_its_historical_name() -> None:
    """The stubs and attempt mixins log under the flat name; the moved module stays on the same logger."""
    import logging

    from agent.compaction import context_compressor

    assert context_compressor.logger is logging.getLogger(OLD)


def test_moved_module_stays_in_its_lint_scopes() -> None:
    """Path guards judge a moved file by its first MOVES key: the flat path, which HX014 already scans."""
    from hermes_agent.compat.paths import original_path
    from scripts.code_health.config import RULES_BY_ID, rule_applies

    assert original_path("agent/compaction/context_compressor.py") == "agent/context_compressor.py"
    assert rule_applies(RULES_BY_ID["HX014"], "agent/compaction/context_compressor.py")


# Seeds a separate copy of the moved module's code under the flat path, as a process that loaded it before the
# update holds it, then imports the new path the way code loaded after the update does. The package is loaded
# first, as in a process started on v1.1.2 or later, so the moved module itself takes over the held state.
_SEED = f"""
    import importlib, importlib.util, sys, types
    import agent.compaction

    def seed():
        spec = importlib.util.spec_from_file_location({OLD!r}, "agent/compaction/context_compressor.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[{OLD!r}] = module
        spec.loader.exec_module(module)
        return module
"""


def test_post_update_code_shares_a_pre_update_process_s_compressor_class_and_pin() -> None:
    _run(_SEED + f"""
    prior = seed()
    assert {NEW!r} not in sys.modules
    new = importlib.import_module({NEW!r})
    assert new is not prior
    assert new.ContextCompressor is prior.ContextCompressor
    built_before = prior.ContextCompressor.__new__(prior.ContextCompressor)
    assert isinstance(built_before, new.ContextCompressor)
    assert new._SUMMARY_ROUTE_PIN is prior._SUMMARY_ROUTE_PIN
    with prior.pin_summary_route({{"provider": "fallback", "model": "m"}}):
        assert new.take_pinned_summary_route() == {{"provider": "fallback", "model": "m"}}
    with new.pin_summary_route(dict(new.DETERMINISTIC_SUMMARY_ROUTE)):
        assert prior.take_deterministic_summary_pin() is True
    """)


def test_unfinished_shim_owns_nothing_and_is_skipped() -> None:
    """The flat shim is in ``sys.modules`` while it imports the new path; the new module builds its own state."""
    _run(f"""
    import contextvars, importlib, sys, types
    sys.modules[{OLD!r}] = types.ModuleType({OLD!r})
    new = importlib.import_module({NEW!r})
    assert new.ContextCompressor.__module__ == {NEW!r}
    assert isinstance(new._SUMMARY_ROUTE_PIN, contextvars.ContextVar)
    """)


def test_pre_update_attributes_of_the_wrong_kind_are_ignored() -> None:
    _run(f"""
    import contextvars, importlib, sys, types
    impostor = types.ModuleType({OLD!r})
    impostor.ContextCompressor, impostor._SUMMARY_ROUTE_PIN = "not a class", object()
    sys.modules[{OLD!r}] = impostor
    new = importlib.import_module({NEW!r})
    assert isinstance(new.ContextCompressor, type) and new.ContextCompressor.__module__ == {NEW!r}
    assert isinstance(new._SUMMARY_ROUTE_PIN, contextvars.ContextVar)
    """)


def test_reload_after_the_shim_rebuilds_the_compressor_class() -> None:
    """After the shim finishes, the flat name IS the moved module; a reload must not pin the stale class."""
    _run(f"""
    import importlib, sys
    import {OLD} as old
    new = sys.modules[{NEW!r}]
    assert old is new
    before = new.ContextCompressor
    importlib.reload(new)
    assert new.ContextCompressor is not before and new.ContextCompressor.__module__ == {NEW!r}
    """)


def test_fresh_process_builds_its_own_state() -> None:
    _run(f"""
    import contextvars, importlib, sys
    new = importlib.import_module({NEW!r})
    assert {OLD!r} not in sys.modules
    assert new.ContextCompressor.__module__ == {NEW!r}
    assert isinstance(new._SUMMARY_ROUTE_PIN, contextvars.ContextVar)
    assert new.take_pinned_summary_route() is None
    """)


# A process started on a release without the ``agent.compaction`` package holds its compressor as
# ``agent.context_compressor`` beside that release's dependencies, some of which lack names the moved file imports
# at module level. The stale copy is the current module minus those names; nothing else differs.
_STALE_DEPENDENCIES = {
    "v0.21.6": ("agent.image_eviction_policy", ("outbound_retired_image_ids",)),
    "v0.23.6": ("persistence.workers.vocabulary",
                ("PROACTIVE_PRUNE_COLD_CREDIT_MODEL_CONFIG_KEY", "PROACTIVE_PRUNE_REARM_MODEL_CONFIG_KEY")),
}


def _pre_package_process(release: str, *, held: bool) -> str:
    module, missing = _STALE_DEPENDENCIES[release]
    return f"""
    import contextlib, contextvars, importlib, importlib.machinery, sys, types
    import agent
    assert "agent.compaction" not in sys.modules

    current = importlib.import_module({module!r})
    stale = types.ModuleType({module!r})
    stale.__dict__.update({{k: v for k, v in vars(current).items() if k not in {missing!r} and not k.startswith("__")}})
    sys.modules[{module!r}] = stale
    assert "agent.compaction" not in sys.modules, "the stale dependency pulled the package in"

    if {held!r}:
        held = types.ModuleType({OLD!r})
        held.__spec__ = importlib.machinery.ModuleSpec({OLD!r}, None)
        held.ContextCompressor = type("ContextCompressor", (), {{}})
        held._SUMMARY_ROUTE_PIN = contextvars.ContextVar("hermes_summary_route_pin", default=None)
        sys.modules[{OLD!r}] = held
"""


@pytest.mark.parametrize("release", sorted(_STALE_DEPENDENCIES))
def test_a_pre_package_process_gets_its_held_compressor_under_the_new_name(release: str) -> None:
    """Code loaded after the update imports the new path; the held engine answers before any stale import runs."""
    _run(_pre_package_process(release, held=True) + f"""
    new = importlib.import_module({NEW!r})
    assert new is held and sys.modules[{NEW!r}] is held
    from {NEW} import ContextCompressor, _SUMMARY_ROUTE_PIN
    assert ContextCompressor is held.ContextCompressor and _SUMMARY_ROUTE_PIN is held._SUMMARY_ROUTE_PIN
    from agent.compaction import context_compressor
    assert context_compressor is held
    """)


@pytest.mark.parametrize("release", sorted(_STALE_DEPENDENCIES))
def test_the_stale_dependency_breaks_a_fresh_load(release: str) -> None:
    """Control: without a held engine the moved module loads fresh and fails on the stale dependency."""
    module, missing = _STALE_DEPENDENCIES[release]
    _run(_pre_package_process(release, held=False) + f"""
    try:
        importlib.import_module({NEW!r})
    except ImportError as exc:
        assert {module!r} in str(exc) and any(name in str(exc) for name in {missing!r}), exc
    else:
        raise AssertionError("the moved module loaded beside a stale dependency")
    """)


def test_a_held_module_still_initializing_is_not_bound() -> None:
    """A flat module mid-import (the shim forwarding here) is never bound in place of the moved module."""
    _run(f"""
    import importlib, importlib.machinery, sys, types
    held = types.ModuleType({OLD!r})
    held.__spec__ = importlib.machinery.ModuleSpec({OLD!r}, None)
    held.__spec__._initializing = True
    held.ContextCompressor = type("ContextCompressor", (), {{}})
    sys.modules[{OLD!r}] = held
    import agent.compaction
    assert {NEW!r} not in sys.modules
    assert importlib.import_module({NEW!r}) is not held
    """)


def test_a_process_on_this_layout_keeps_one_module() -> None:
    """Once the flat shim has run, both names are the moved module; importing the package again binds nothing."""
    _run(f"""
    import importlib, sys
    import {OLD} as old
    import agent.compaction
    importlib.reload(agent.compaction)
    assert sys.modules[{NEW!r}] is old and old.__name__ == {NEW!r}
    """)
