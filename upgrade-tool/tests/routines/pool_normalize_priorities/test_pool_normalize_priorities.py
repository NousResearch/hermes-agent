from unittest.mock import Mock

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.pool_open_memory import Memory, Work
from hermes_upgrade.routines.pool_normalize_priorities import VARIANTS


def test_manual_first_then_rank_preserves_row_slots():
    rows = [
        {"id": "p", "source": "hermes_pkce", "label": "L", "priority": 4},
        {"id": "m", "source": " Manual:a ", "label": "M", "priority": 8},
        {"id": "e", "source": "env:ANTHROPIC_TOKEN", "label": "N", "priority": 2},
    ]
    work = Work("anthropic", {}, rows, [row.copy() for row in rows])
    state = PassState("0.20.1", Mock(spec=HomeView), "auth.json#anthropic", Memory(), Mock(spec=StepContext))
    (variant,) = VARIANTS
    assert callable(variant.pending) and variant.run is not None
    assert variant.pending(work, state)
    variant.run(work, state)
    assert [(row["id"], row["priority"]) for row in work.rows] == [("p", 2), ("m", 0), ("e", 1)]
    assert not variant.pending(work, state)
