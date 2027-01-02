"""``limit`` in a ``/models`` item holds token caps, never prices (#166037)."""

from agent.model_metadata import _extract_pricing


def test_token_limits_are_not_read_as_pricing():
    payload = {"id": "local/model", "limit": {"context": 262144, "output": 262136}}

    assert _extract_pricing(payload) == {}


def test_cost_is_still_read_when_limit_comes_first():
    payload = {
        "id": "vendor/model",
        "limit": {"context": 262144, "output": 262136},
        "cost": {"input": "0.000001", "output": "0.000002"},
    }

    assert _extract_pricing(payload) == {"prompt": "0.000001", "completion": "0.000002"}
