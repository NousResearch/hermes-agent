from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.pool_open_memory import Memory, Work
from hermes_upgrade.routines.pool_prune_borrowed_grants import VARIANTS


@pytest.mark.parametrize("variant", VARIANTS, ids=lambda variant: variant.since)
def test_prune_known_custom_source_without_negative_external_lookup(variant):
    rows = [{"source": "config:retired"}, {"source": "env:UNKNOWN"}, {"source": "manual"}]
    work = Work("custom:alpha", {}, rows, rows.copy())
    state = PassState(
        variant.since, Mock(spec=HomeView), "auth.json#custom:alpha", Memory(cfg={}), Mock(spec=StepContext)
    )
    assert callable(variant.pending) and variant.run is not None
    assert variant.pending(work, state)
    variant.run(work, state)
    assert [row["source"] for row in work.rows] == ["env:UNKNOWN", "manual"]
    assert not variant.pending(work, state)
