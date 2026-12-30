"""Native Windows can install the base Matrix extra without python-olm."""

import pytest


@pytest.mark.platforms("windows")
def test_plain_matrix_visible_on_windows():
    import hermes_cli.gateway as gateway_mod

    keys = [row["key"] for row in gateway_mod._all_platforms()]
    assert keys.count("matrix") == 1
