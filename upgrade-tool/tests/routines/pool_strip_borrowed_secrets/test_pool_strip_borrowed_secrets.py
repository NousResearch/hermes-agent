from unittest.mock import Mock

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.pool_open_memory import Memory, Work
from hermes_upgrade.routines.pool_strip_borrowed_secrets import VARIANTS


def test_top_level_classification_preserves_source_metadata():
    borrowed = {
        "source": "env:FIXTURE",
        "clientId": "fixture-id",
        "clientSecret": "fixture-only",
        "agentKey": "fixture-another",
        "secret_fingerprint": "sha256:historical",
        "nested": {"token": "fixture-third"},
    }
    owned = {"source": "Manual:fixture", "clientSecret": "fixture-owned"}
    work = Work("openai-api", {}, [borrowed, owned], [borrowed.copy(), owned.copy()])
    state = PassState("0.20.1", Mock(spec=HomeView), "auth.json#openai-api", Memory(), Mock(spec=StepContext))
    (variant,) = VARIANTS
    assert callable(variant.pending) and variant.run is not None
    assert variant.pending(work, state)
    variant.run(work, state)
    assert work.dirty  # The writer removes secrets, after all in-memory comparisons are finished.
    assert work.rows[0]["clientSecret"] == "fixture-only"
    work.raw_rows = [owned]
    assert not variant.pending(work, state)


def test_a_borrower_tests_the_root_rows_it_loaded():
    # P4-03a: v2026.9.21 agent/credential_pool.py:2991-2996 tests the rows the load read; for a
    # profile whose slice the strict heal emptied those are the root's (hermes_cli/auth.py:870-894).
    from hermes_upgrade.passes.pool_open_memory import Fork

    raw = {"id": "reference", "source": "env:FIXTURE", "auth_type": "oauth", "refresh_token": "fixture"}
    root = {"credential_pool": {"anthropic": [raw]}}
    (variant,) = VARIANTS
    for update_only, damaged, expected in ((True, False, True), (False, False, False), (True, True, False)):
        memory = Memory(fork=Fork({}, root, damaged=damaged), fallback_update_only=update_only)
        work = Work("anthropic", {}, [], [])
        state = PassState("0.21.4", Mock(spec=HomeView), "auth.json#anthropic", memory,
                          Mock(spec=StepContext))
        assert variant.pending(work, state) is expected
        variant.run(work, state)
        assert work.dirty is expected
    clean = {key: value for key, value in raw.items() if key != "refresh_token"}
    memory = Memory(fork=Fork({}, {"credential_pool": {"anthropic": [clean]}}), fallback_update_only=True)
    state = PassState("0.21.4", Mock(spec=HomeView), "auth.json#anthropic", memory, Mock(spec=StepContext))
    assert not variant.pending(Work("anthropic", {}, [], []), state)
