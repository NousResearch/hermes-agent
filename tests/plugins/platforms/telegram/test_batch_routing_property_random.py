"""Random and unbound-start Telegram batch routing property cases."""
import pytest

from tests.plugins.platforms.telegram.test_batch_routing_property import (
    RANDOM_AND_FIRST_BINDING_CASES,
    assert_batch_routing_case,
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "steps",
    RANDOM_AND_FIRST_BINDING_CASES,
    ids=[f"case{n}" for n in range(len(RANDOM_AND_FIRST_BINDING_CASES))],
)
async def test_random_and_first_binding_events_stay_in_own_topic(tmp_path, steps):
    await assert_batch_routing_case(tmp_path, steps)
