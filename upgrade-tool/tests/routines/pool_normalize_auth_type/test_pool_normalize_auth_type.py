from unittest.mock import Mock

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.pool_open_memory import Memory, Work
from hermes_upgrade.routines.pool_normalize_auth_type import VARIANTS


def test_missing_default_is_not_a_write_trigger_but_explicit_null_is():
    missing = {"id": "missing"}
    seen = {"id": "known", "auth_type": None}
    work = Work("openai-api", {}, [missing], [missing.copy()])
    state = PassState("0.20.1", Mock(spec=HomeView), "auth.json#openai-api", Memory(), Mock(spec=StepContext))
    (variant,) = VARIANTS
    assert callable(variant.pending) and variant.run is not None
    assert not variant.pending(work, state)
    work.raw_rows.append(seen)
    work.rows.append(seen.copy())
    assert variant.pending(work, state)
    variant.run(work, state)
    assert work.dirty
    assert [row["auth_type"] for row in work.rows] == ["api_key", "api_key"]
