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
