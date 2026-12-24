"""A pass may declare its home holds per target."""

import pytest
from harness import CATALOGUE

from hermes_upgrade.engine.api import Hold, UpgradeError
from hermes_upgrade.passes import plan
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.state_open import BINDING, VARIANTS

EARLY = Hold("early", lambda home: None)
LATE = Hold("late", lambda home: None)
TARGET = "0.23.1"


def registry(holds: object) -> Registry:
    # Every target of the pass: its variants for other targets must stay planned as it grows.
    slots = {t: {"state-open": seq["state-open"]} for t, seq in plan.PLANS.items() if "state-open" in seq}
    return Registry(slots, plan.PASSES, {"state-open": BINDING}, VARIANTS, {"state-open": holds}, **CATALOGUE)


def test_tuple_holds_at_every_target() -> None:
    assert registry((EARLY,)).holds(TARGET) == (EARLY,)


def test_mapping_selects_the_target() -> None:
    assert registry({TARGET: (LATE,)}).holds(TARGET) == (LATE,)
    assert registry({}).holds(TARGET) == ()


@pytest.mark.parametrize("bad", [{"9.9.9": (EARLY,)}, {TARGET: [EARLY]}, {TARGET: ("x",)}, [EARLY]])
def test_invalid_declarations_are_rejected(bad: object) -> None:
    with pytest.raises(UpgradeError, match="invalid holds"):
        registry(bad)
