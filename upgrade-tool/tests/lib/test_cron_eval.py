"""The differential uses unpacked upstream wheels under UV_CACHE_DIR/archive-v0."""

import hashlib
import json
import os
import random
import re
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from hermes_upgrade import RELEASES, _vendor
from hermes_upgrade._vendor import croniter_6_0_0, croniter_6_2_4
from hermes_upgrade.lib.cron_eval import CronError, evaluator

VENDOR = Path(_vendor.__file__).parent


def test_original_bytes() -> None:
    manifest = (VENDOR / 'VENDORED.md').read_text(encoding='utf-8')
    hashes = re.findall(r'^([0-9a-f]{64})  (\S+)$', manifest, re.MULTILINE)
    names = ('__init__.py', 'croniter.py', 'LICENSE')
    files = {f'croniter_{v}/{name}' for v in ('6_0_0', '6_2_4') for name in names}
    assert {name for _, name in hashes} == files
    for digest, name in hashes:
        assert hashlib.sha256((VENDOR / name).read_bytes()).hexdigest() == digest, name


def test_pins() -> None:
    for target in RELEASES:
        old = RELEASES.index(target) <= RELEASES.index('0.22.5')
        assert evaluator(target).version == ('6.0.0' if old else '6.2.4')
    with pytest.raises(CronError):
        evaluator('unreleased')


@pytest.mark.parametrize(('expr', 'old', 'new'), [
    ('30 2 * * *', '03-10T02:30:00-05:00', '03-10T03:00:00-04:00'),
    ('0 9 * * *', '03-10T08:00:00-04:00', '03-10T09:00:00-04:00'),
    ('0 12 * * MON', '03-11T11:00:00-04:00', '03-11T12:00:00-04:00'),
    ('@monthly', '03-31T23:00:00-04:00', '04-01T00:00:00-04:00'),
    ('15 8 * * MON-FRI', '03-11T07:15:00-04:00', '03-11T08:15:00-04:00'),
])
def test_transition(expr: str, old: str, new: str) -> None:
    # Fixed 2024 test fixture even on Windows without a system TZPATH. Never a production fallback.
    import pytz

    with (Path(pytz.__file__).parent / 'zoneinfo/America/New_York').open('rb') as fixture:
        base = datetime(2024, 3, 9, 23, tzinfo=ZoneInfo.from_file(fixture))
    for target, expected in [('0.22.5', old), ('0.22.6', new)]:
        assert next(evaluator(target).following(expr, base)).isoformat() == '2024-' + expected


def test_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(croniter_6_0_0.croniter, 'probe', True, raising=False)
    assert not hasattr(croniter_6_2_4.croniter, 'probe')
    script = '''
import sys, importlib.util
from datetime import datetime, UTC
before = importlib.util.find_spec('croniter')
from hermes_upgrade.lib.cron_eval import evaluator
for target in ('0.22.5', '0.22.6'):
    assert next(evaluator(target).following('@daily', datetime(2024,1,1,tzinfo=UTC))).day == 2
assert 'croniter' not in sys.modules
assert importlib.util.find_spec('croniter') == before
'''
    for fake in (False, True):
        if fake:
            (tmp_path / 'croniter.py').write_text('raise AssertionError()', encoding='utf-8')
        subprocess.run([sys.executable, '-B', '-c', script], cwd=tmp_path, check=True)


@pytest.mark.parametrize('target', ['0.22.5', '0.22.6'])
def test_redaction_and_clock(target: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_clock():
        pytest.fail('ambient clock read')

    for package in (croniter_6_0_0, croniter_6_2_4):
        monkeypatch.setattr(package.cron_m, 'time', no_clock)
    ev = evaluator(target)
    base = datetime(2024, 1, 1, tzinfo=UTC)
    assert ev.is_valid('@daily') and not ev.is_valid('private')
    assert ev.previous('@daily', base) == base
    assert next(ev.following('@daily', base)).day == 2
    with pytest.raises(CronError, match=r'^cron evaluation failed$'):
        next(ev.following('private', base))
    with pytest.raises(CronError, match=r'^cron evaluation failed$'):
        ev.previous('private', base)


# Run only the unmodified distribution in the child. Keep the two cursor advances
# together, and compare fold separately (aware equality can hide a fold change).
ORACLE = '''
import json, sys
from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import croniter
assert Path(croniter.__file__).resolve().parent == Path.cwd().resolve() / 'croniter'
for expr, zone, instant in json.load(sys.stdin):
    base = datetime.fromisoformat(instant).astimezone(ZoneInfo(zone))
    try:
        croniter.croniter(expr)
        row = [True]
    except Exception:
        row = [False]
    for start in (base, base.replace(tzinfo=None)):
        try:
            cursor = croniter.croniter(expr, start)
            for _ in range(2):
                dt = cursor.get_next(datetime)
                row.append([dt.isoformat(), dt.fold])
        except Exception:
            row.append(None)
    try:
        dt = croniter.croniter(str(expr), base + timedelta(seconds=1)).get_prev(datetime)
        row.append([dt.isoformat(), dt.fold])
    except Exception:
        row.append(None)
    print(json.dumps(row))
'''


def cases():
    rng = random.Random(761394)
    expressions = (
        '30 2 * * *', '30 1 * * *', '0 0 29 FEB *', '0 0 L * *', '0 0 31 * *',
        '@daily', '@hourly', '@weekly', '@monthly', '@yearly', '0 9 * * MON-FRI',
        '0,15,45 1-7 * JAN,MAR *', '*/7 * * * *', '0 12 * * SUN#2', '* * * * * */5',
        '0 0 1W * *', 'bad', '60 * * * *', '*/0 * * * *', '0 3 * * 7',
    )
    anchors = [
        ('America/New_York', 3, 10, 7), ('America/New_York', 11, 3, 6),
        ('Europe/Warsaw', 3, 31, 1), ('Europe/Warsaw', 10, 27, 1),
        ('Australia/Lord_Howe', 10, 5, 15), ('Australia/Lord_Howe', 4, 6, 15),
        ('UTC', 2, 29, 0), ('Asia/Kathmandu', 1, 31, 18), ('UTC', 12, 31, 23),
    ]
    for i in range(20_000):
        zone, month, day, hour = rng.choice(anchors)
        instant = datetime(2024, month, day, hour, tzinfo=UTC) + timedelta(
            seconds=rng.randrange(-86400, 86400), microseconds=i,
        )
        expr = rng.choice(expressions) if i % 3 else f'{rng.randrange(60)} {rng.randrange(24)} * * *'
        yield expr, zone, instant.isoformat()


@pytest.mark.parametrize(('target', 'version'), [('0.22.5', '6.0.0'), ('0.22.6', '6.2.4')])
def test_wheel(target: str, version: str) -> None:
    cache = Path(os.environ.get('UV_CACHE_DIR', Path.home() / '.cache/uv')) / 'archive-v0'
    metadata = next(cache.glob(f'*/croniter-{version}.dist-info/METADATA'), None)
    if metadata is None:
        pytest.skip(f'provide UV_CACHE_DIR containing unpacked croniter {version} for differential')
    triples = list(cases())
    assert len(set(triples)) == 20_000
    result = subprocess.run(
        [sys.executable, '-B', '-W', 'error::DeprecationWarning', '-c', ORACLE],
        cwd=metadata.parents[1], env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'},
        input=json.dumps(triples), capture_output=True, text=True, check=True,
    )
    ev = evaluator(target)
    for (expr, zone, instant), line in zip(triples, result.stdout.splitlines(), strict=True):
        base = datetime.fromisoformat(instant).astimezone(ZoneInfo(zone))
        row: list[object] = [ev.is_valid(expr)]
        for start in (base, base.replace(tzinfo=None)):
            cursor = ev.following(expr, start)
            try:
                for _ in range(2):
                    dt = next(cursor)
                    row.append([dt.isoformat(), dt.fold])
            except CronError:
                row.append(None)
        try:
            dt = ev.previous(expr, base)
            row.append([dt.isoformat(), dt.fold])
        except CronError:
            row.append(None)
        assert row == json.loads(line), (expr, zone, instant)
