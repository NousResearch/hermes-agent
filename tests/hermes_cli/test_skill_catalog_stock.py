"""Exercise stock Skills/auth bytes against the current pinned main capture."""
import json
from pathlib import Path

from hermes_constants import get_hermes_home
from tests.hermes_cli._skill_catalog_stock_capture import capture


def test_providerless_profile_states_match_current_main():
    frozen = json.loads((Path(__file__).parents[1] / 'fixtures/skill_catalog/stock_profiles.json').read_text())
    for state, expected in frozen['states'].items():
        assert capture(get_hermes_home(), state) == expected, state
