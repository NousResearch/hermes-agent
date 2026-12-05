"""An exact-id session row carries its delegate provenance (regression for #162515).

The Desktop resolves a stored session by id and keeps a delegate child out of the Sessions list on
``is_internal_child``; that guard is dead unless the dashboard's detail projection carries the bit.
"""
from __future__ import annotations

import pytest

from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session


@pytest.mark.parametrize("model_config,expected", [
    ({"_delegate_from": "parent"}, True),
    ({"_branched_from": "parent"}, False),
])
def test_session_detail_projects_delegate_provenance(model_config, expected, _isolate_hermes_home):
    from starlette.testclient import TestClient

    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app
    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    with open_persistence(profile_scope(home=home)) as store:
        seed_session(store, "parent", "local")
        seed_session(store, "child", "subagent", parent_session_id="parent", model_config=model_config)

    client = TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    response = client.get("/api/sessions/child")
    assert response.status_code == 200, response.text

    assert response.json()["is_internal_child"] is expected
