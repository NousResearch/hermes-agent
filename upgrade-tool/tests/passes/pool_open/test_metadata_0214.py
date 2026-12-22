"""A 0.21.4 save must not discard newly persisted credential metadata."""

import pytest
from test_pool_open import execute
from test_review_repairs import put, view


@pytest.mark.parametrize("source,target", [("0.21.3", "0.21.4"), ("0.21.4", "0.21.5")])
def test_save_carries_sticky_reset_and_per_model_cooldowns(tmp_path, source, target):
    auth = tmp_path / "auth.json"
    fields = {
        "status_cleared_at": 10.0,
        "model_cooldowns": {"example model": 20.0},
        "example_plugin_metadata": {"flag": True},
    }
    put(
        auth,
        {"providers": {}, "credential_pool": {"anthropic": [{"id": "fixture", "priority": 4, **fields}]}},
    )
    result, skipped = execute(tmp_path, source, target)
    assert not result.owed and skipped == [False]
    (row,) = view(auth)["credential_pool"]["anthropic"]
    assert row["priority"] == 0
    assert {key: row.get(key) for key in fields} == fields
