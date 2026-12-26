"""Unit tests for the boot-time version-consistency guard (kanban t_03f60cb6).

Covers the acceptance criteria: the guard triggers on a simulated skew (both
legs — mismatched distribution version and missing compat symbol) and stays
silent on a clean install. The simulated-skew cases inject their inputs, so
they never touch the real install.
"""

import pytest

from hermes_cli import _startup_guard as guard

_TREE = "/tree/hermes_cli/__init__.py"
_COMPAT = "/tree/hermes_cli/_subprocess_compat.py"


def test_matching_versions_and_symbols_are_silent():
    assert (
        guard.evaluate_startup_version_consistency(
            loaded_version="1.0.6",
            expected_version="1.0.6",
            module_path=_TREE,
            compat_module_path=_COMPAT,
            missing_symbols=[],
        )
        is None
    )


def test_version_skew_message_names_module_path_and_both_versions():
    message = guard.evaluate_startup_version_consistency(
        loaded_version="1.0.5",
        expected_version="1.1.1",
        module_path=_TREE,
        compat_module_path=_COMPAT,
        missing_symbols=[],
    )
    assert message is not None
    assert _TREE in message
    assert "1.0.5" in message
    assert "1.1.1" in message


def test_missing_compat_symbol_is_reported():
    message = guard.evaluate_startup_version_consistency(
        loaded_version="1.1.1",
        expected_version="1.1.1",
        module_path=_TREE,
        compat_module_path=_COMPAT,
        missing_symbols=["agent_job_prefix"],
    )
    assert message is not None
    assert "agent_job_prefix" in message


def test_absent_distribution_metadata_skips_version_leg():
    # A bare source checkout has no installed distribution: that is not skew.
    assert (
        guard.evaluate_startup_version_consistency(
            loaded_version=None,
            expected_version="1.1.1",
            module_path=_TREE,
            compat_module_path=_COMPAT,
            missing_symbols=[],
        )
        is None
    )


def test_verify_raises_on_simulated_stale_distribution(monkeypatch):
    monkeypatch.setattr(
        guard,
        "_loaded_distribution_version",
        lambda distribution=guard.DISTRIBUTION: "0.0.1-stale",
    )
    with pytest.raises(guard.StartupVersionSkew) as raised:
        guard.verify_startup_version_consistency()
    text = str(raised.value)
    assert "0.0.1-stale" in text
    assert "hermes_cli" in text  # the loaded module path is named


def test_verify_raises_on_simulated_missing_symbol(monkeypatch):
    monkeypatch.setattr(
        guard,
        "_missing_compat_symbols",
        lambda: (["agent_job_prefix"], _COMPAT),
    )
    with pytest.raises(guard.StartupVersionSkew) as raised:
        guard.verify_startup_version_consistency()
    assert "agent_job_prefix" in str(raised.value)


def test_clean_checkout_is_silent():
    # The real tree under the test interpreter: consistent versions and the
    # compat symbols present → no raise, no output.
    guard.verify_startup_version_consistency()
