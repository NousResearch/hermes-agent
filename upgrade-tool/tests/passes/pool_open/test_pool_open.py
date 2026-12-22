"""Exercise the complete first credential pool sequence through the engine."""

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock

from hermes_upgrade.detect import detect
from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run
from hermes_upgrade.lib.writers import WINDOWS
from hermes_upgrade.passes import plan
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.machine import Machine

SOURCE = "0.20.0"
TARGET = "0.20.1"
PASS = "pool-open"


def execute(
    root: Path,
    source: str = SOURCE,
    target: str = TARGET,
    *,
    machine: Machine | None = None,
    evidence: api.Evidence | None = None,
    modeled_start: bool | None = None,
):
    from hermes_upgrade.passes.pool_open import BINDING, NOTICES, VARIANTS

    slots = plan.PLANS[target][PASS]
    keys = {(slot.routine, slot.since) for slot in slots}
    variants = [v for v in VARIANTS if (v.routine, v.since) in keys]
    binding = replace(BINDING, machine=machine)
    if modeled_start is not None:
        binding = replace(binding, modeled_start=modeled_start)
    only = Registry(
        {target: {PASS: slots}},
        plan.PASSES,
        {PASS: binding},
        variants,
        notice_rows={key: plan.NOTICES[key] for key in NOTICES},
        notice_predicates=NOTICES,
    )
    reporter = Mock(spec=api.Reporter)
    installation = discover(root)
    result = run(
        installation,
        [api.Migration(source, target, only.steps(target), notices=only.notices(target))],
        reporter=reporter,
        evidence=evidence if evidence is not None else detect(installation),
    )
    return result, [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list]


def test_owned_anthropic_auth_type_precedes_projection(tmp_path: Path):
    auth = tmp_path / "auth.json"
    auth.write_text(
        json.dumps(
            {
                "version": 1,
                "providers": {},
                "credential_pool": {
                    "anthropic": [
                        {
                            "id": "fixture",
                            "source": "env:ANTHROPIC_TOKEN",
                            "priority": 8,
                            "auth_type": "api_key",
                            "access_token": "sk-ant-oat-OBVIOUSLY-FAKE",
                        }
                    ],
                    "other": [{"id": "neighbour"}],
                },
            }
        ),
        encoding="utf-8",
    )
    auth.chmod(0o600)
    start = datetime.now(UTC)
    result, skipped = execute(tmp_path)
    assert not result.owed
    assert skipped == [False]
    document = json.loads(auth.read_bytes())
    stamp = document["updated_at"]
    assert start <= datetime.fromisoformat(stamp) <= datetime.now(UTC)
    expected = {
        "version": 1,
        "providers": {},
        "credential_pool": {
            "anthropic": [
                {
                    "id": "fixture",
                    "label": "env:ANTHROPIC_TOKEN",
                    "auth_type": "oauth",
                    "priority": 0,
                    "source": "env:ANTHROPIC_TOKEN",
                    "last_status": None,
                    "last_status_at": None,
                    "last_error_code": None,
                    "last_error_reason": None,
                    "last_error_message": None,
                    "last_error_reset_at": None,
                    "request_count": 0,
                    "secret_fingerprint": "sha256:f6d52920cacfd648",
                }
            ],
            "other": [{"id": "neighbour"}],
        },
        "updated_at": stamp,
    }
    assert auth.read_bytes() == (json.dumps(expected, indent=2) + "\n").encode()
    snapshot = auth.stat()
    assert execute(tmp_path)[1] == [True]
    assert (auth.stat().st_ino, auth.stat().st_mtime_ns) == (snapshot.st_ino, snapshot.st_mtime_ns)


def test_windows_writer_uses_crlf_on_changed_auth(tmp_path: Path):
    auth = tmp_path / "auth.json"
    auth.write_bytes(b'{"providers":{},"credential_pool":{"anthropic":[{"id":"manual","priority":3}]}}')
    machine = replace(Machine.current(), platform=WINDOWS)
    result, skipped = execute(tmp_path, machine=machine)
    assert not result.owed and skipped == [False]
    content = auth.read_bytes()
    stamp = json.loads(content)["updated_at"]
    expected = {
        "providers": {},
        "credential_pool": {
            "anthropic": [
                {
                    "id": "manual",
                    "label": "anthropic",
                    "auth_type": "api_key",
                    "priority": 0,
                    "source": "manual",
                    "access_token": "",
                    "last_status": None,
                    "last_status_at": None,
                    "last_error_code": None,
                    "last_error_reason": None,
                    "last_error_message": None,
                    "last_error_reset_at": None,
                    "request_count": 0,
                }
            ]
        },
        "version": 1,
        "updated_at": stamp,
    }
    assert content == (json.dumps(expected, indent=2) + "\n").replace("\n", "\r\n").encode()
    assert execute(tmp_path, machine=machine)[1] == [True]
