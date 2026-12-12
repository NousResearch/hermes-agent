from unittest.mock import Mock

import pytest

from hermes_upgrade.passes.api import PassState
from hermes_upgrade.routines.messages_display_slots import VARIANTS


@pytest.mark.parametrize("variant", VARIANTS, ids=lambda variant: variant.since)
def test_display_variant_is_inert_even_when_run_directly(variant):
    state = Mock(spec=PassState)
    assert variant.pending(None, state) is False
    assert variant.run(None, state) is None
    assert not state.mock_calls
