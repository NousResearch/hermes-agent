"""The caller tag travels from a oneshot create request into the stored session row."""

import copy
import json

import pytest

from gateway.session_policy import build_policy
from hermes_cli.config_defaults import DEFAULT_CONFIG
from persistence.core.errors import AuthorityRefusal
from persistence.sqlite.authority._local import _row_caller


def _policy(params):
    return build_policy(params, copy.deepcopy(DEFAULT_CONFIG), private_secrets={})


def test_oneshot_create_freezes_the_caller_into_the_request():
    policy = _policy({"source": "oneshot", "caller": "script:relay.py", "cwd": "/tmp"})

    assert json.loads(policy.request_json)["caller"] == "script:relay.py"
    assert _row_caller({"source": policy.source, "request_json": policy.request_json}) == "script:relay.py"


def test_blank_caller_is_refused():
    with pytest.raises(AuthorityRefusal) as refusal:
        _policy({"source": "oneshot", "caller": "   ", "cwd": "/tmp"})

    assert refusal.value.field == "caller"


def test_every_oneshot_policy_names_its_caller():
    assert _row_caller({"source": "oneshot", "request_json": '{"caller": "script:relay.py"}'}) == "script:relay.py"
    assert _row_caller({"source": "oneshot", "request_json": '{"client": {"name": "my-client"}}'}) == "client:my-client"
    assert _row_caller({"source": "oneshot", "request_json": "{}"}) == "client:unknown"
    assert _row_caller({"source": "cli", "request_json": '{"caller": "script:relay.py"}'}) is None
    assert _row_caller({"source": "cron", "request_json": '{"client": {"name": "my-client"}}'}) is None


def test_caller_is_collapsed_to_one_line():
    policy = {"source": "oneshot", "request_json": json.dumps({"caller": "  script:\n\trelay.py  "})}

    assert _row_caller(policy) == "script: relay.py"
