from unittest.mock import Mock

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.pool_open_memory import Memory, Work
from hermes_upgrade.routines.pool_seed_custom import VARIANTS


def test_model_url_requires_matching_custom_entry_and_respects_suppression():
    cfg = {"model": {"provider": "custom", "base_url": "https://test.invalid/", "api": "FIXTURE-NOT-A-TOKEN"}}
    memory = Memory(cfg=cfg, custom={"custom:alpha": {"base_url": "https://test.invalid", "name": "alpha"}})
    work = Work("custom:alpha", {"suppressed_sources": {"custom:alpha": ["model_config"]}}, [], [])
    state = PassState("0.20.1", Mock(spec=HomeView), "auth.json#custom:alpha", memory, Mock(spec=StepContext))
    variant = VARIANTS[0]
    assert callable(variant.pending) and variant.run is not None
    assert not variant.pending(work, state)
    work.doc.clear()
    assert variant.pending(work, state)
    variant.run(work, state)
    assert [row["source"] for row in work.rows] == ["model_config"]
    assert not variant.pending(work, state)
