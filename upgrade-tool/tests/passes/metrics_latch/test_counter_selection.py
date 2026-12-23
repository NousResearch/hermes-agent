import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime

import pytest
from test_metrics_latch import DATUM, TARGETS, execute, seed

from hermes_upgrade.passes.machine import Machine

TASK = 'daily_once:hermes.task_run.started:'


@pytest.mark.parametrize('target', TARGETS)
def test_carry_tagged_counters_only(tmp_path, monkeypatch, target):
    machine = replace(Machine.current(), now=lambda: datetime(2026, 7, 31, tzinfo=UTC))
    monkeypatch.setattr(Machine, 'current', classmethod(lambda cls: machine))
    valid = {
        'daily_once:hermes.client.active:{}',
        'daily_once:hermes.setup.completed:{"provider":"local"}',  # surface elided
        TASK + '{"entrypoint":"interactive","execution_surface":"cli","platform":"none"}',
        TASK + '{"entrypoint":"interactive","execution_surface":"cli"}',  # legacy
    }
    invalid = {
        TASK + '{"entrypoint":"interactive","execution_surface":"fake"}',
        TASK + '{"entrypoint":"interactive"}',
        TASK + '{"entrypoint":"interactive","execution_surface":"cli","extra":"none"}',
        TASK + '{"entrypoint": "interactive","execution_surface":"cli"}',
        TASK + '{"entrypoint":"interactive","entrypoint":"interactive","execution_surface":"cli"}',
        'daily_once:hermes.setup.completed:{"provider":"local","surface":"cli"}',
        'daily_once:hermes.model_call.count:{"call_role":"primary","locality":"unknown",'
        '"model_family":"unknown","outcome":"success","provider_family":"unknown"}',
    }
    path = tmp_path / DATUM
    day = '2026-07-14'
    seed(path, [(key, day) for key in valid | invalid])
    execute(tmp_path, target)
    with closing(sqlite3.connect(path)) as db:
        actual = dict(db.execute('SELECT key,value FROM telemetry_state'))
    assert actual == dict.fromkeys(invalid | {key + '@' + day for key in valid}, day)
