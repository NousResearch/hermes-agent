"""The differential uses unpacked upstream wheels under UV_CACHE_DIR/archive-v0."""

import hashlib
import json
import os
import random
import re
import subprocess
import sys
import zoneinfo
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from hermes_upgrade import RELEASES, _vendor
from hermes_upgrade._vendor import croniter_6_0_0, croniter_6_2_4
from hermes_upgrade.lib.cron_eval import CronError, evaluator

VENDOR = Path(_vendor.__file__).parent


def fixture_path(key: str) -> Path:
    # Fixed test-only TZif data (pytz's copy) even without a system TZPATH or tzdata, as on
    # Windows. Never a production fallback: passes take the zone the machine supplies.
    import pytz

    return Path(pytz.__file__).parent / 'zoneinfo' / key


def fixture_zone(key: str) -> ZoneInfo:
    with fixture_path(key).open('rb') as fixture:
        return ZoneInfo.from_file(fixture)


@pytest.fixture
def no_ambient_zones() -> Iterator[None]:
    # ZoneInfo(key) finds no system zone data here, so the fixture files are the only zone input.
    zoneinfo.reset_tzpath([])
    zoneinfo.ZoneInfo.clear_cache()
    try:
        yield
    finally:
        zoneinfo.reset_tzpath()
        zoneinfo.ZoneInfo.clear_cache()


def manifest_block(manifest: str, heading: str, info: str) -> str:
    match = re.search(rf'^{re.escape(heading)}.*?^```{info}\n(.*?)^```$', manifest, re.MULTILINE | re.DOTALL)
    assert match, heading
    return match.group(1)


def digests(block: str) -> dict[str, str]:
    rows = re.findall(r'^([0-9a-f]{64})  (\S+)$', block, re.MULTILINE)
    assert len(rows) == len(block.splitlines())
    return {name: digest for digest, name in rows}


def unpatch(text: str, hunks: list[list[str]]) -> str:
    # Reverse-apply exact hunks: each installed span must occur once and become the wheel span.
    for hunk in hunks:
        installed = ''.join(line[1:] + '\n' for line in hunk if line[0] in ' +')
        wheel = ''.join(line[1:] + '\n' for line in hunk if line[0] in ' -')
        assert text.count(installed) == 1, hunk
        text = text.replace(installed, wheel)
    return text


def test_original_bytes() -> None:
    # The wheel bytes stay provable: installed files minus the documented patch hash to the wheel digests.
    manifest = (VENDOR / 'VENDORED.md').read_text(encoding='utf-8')
    wheel = digests(manifest_block(manifest, 'Wheel SHA-256', 'text'))
    installed = digests(manifest_block(manifest, 'SHA-256 of the installed', 'text'))
    names = ('__init__.py', 'croniter.py', 'LICENSE')
    assert set(wheel) == {f'croniter_{v}/{name}' for v in ('6_0_0', '6_2_4') for name in names}
    hunks: dict[str, list[list[str]]] = {}
    current: list[str] = []
    for line in manifest_block(manifest, '## Local patch', 'diff').splitlines():
        if line.startswith('+++ b/'):
            hunks[line[6:]] = []
        elif line.startswith('@@ '):
            current = []
            hunks[list(hunks)[-1]].append(current)
        elif not line.startswith('--- a/'):
            current.append(line or ' ')  # Markdown keeps no trailing blank; GNU patch reads it as context
    assert set(installed) == set(hunks) == {'croniter_6_0_0/croniter.py', 'croniter_6_2_4/croniter.py'}
    for name, digest in wheel.items():
        data = (VENDOR / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == installed.get(name, digest), name
        if name in hunks:
            data = unpatch(data.decode('utf-8'), hunks[name]).encode('utf-8')
        assert hashlib.sha256(data).hexdigest() == digest, name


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
def test_transition(expr: str, old: str, new: str, no_ambient_zones: None) -> None:
    base = datetime(2024, 3, 9, 23, tzinfo=fixture_zone('America/New_York'))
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


@pytest.mark.parametrize('target', ['0.22.5', '0.22.6'])
@pytest.mark.parametrize('expr', ['0 0 31 FEB *', '0 0 30 2 *', '0 0 31 APR,JUN,SEP,NOV *'])
def test_accepted_without_occurrence(target: str, expr: str) -> None:
    # Validation is constructor acceptance as tagged (cron/jobs.py), not "has a next run":
    # the expression is valid and every iteration form fails. Malformed syntax is the other case.
    ev = evaluator(target)
    base = datetime(2024, 1, 1, tzinfo=UTC)
    assert ev.is_valid(expr)
    with pytest.raises(CronError, match=r'^cron evaluation failed$'):
        next(ev.following(expr, base))
    with pytest.raises(CronError, match=r'^cron evaluation failed$'):
        next(ev.following(expr, base.replace(tzinfo=None)))
    with pytest.raises(CronError, match=r'^cron evaluation failed$'):
        ev.previous(expr, base)
    assert not ev.is_valid('0 0 32 FEB *')


# Run only the unmodified distribution in the child. Keep the two cursor advances
# together, and compare fold separately (aware equality can hide a fold change).
ORACLE = '''
import json, sys
from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import croniter
assert Path(croniter.__file__).resolve().parent == Path.cwd().resolve() / 'croniter'
data = json.load(sys.stdin)
zones = {}
for key, path in data['zones'].items():
    with open(path, 'rb') as fixture:
        zones[key] = ZoneInfo.from_file(fixture)
for expr, zone, instant in data['cases']:
    base = datetime.fromisoformat(instant).astimezone(zones[zone])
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
def test_wheel(target: str, version: str, no_ambient_zones: None) -> None:
    cache = Path(os.environ.get('UV_CACHE_DIR', Path.home() / '.cache/uv')) / 'archive-v0'
    metadata = next(cache.glob(f'*/croniter-{version}.dist-info/METADATA'), None)
    if metadata is None:
        pytest.skip(f'provide UV_CACHE_DIR containing unpacked croniter {version} for differential')
    triples = list(cases())
    assert len(set(triples)) == 20_000
    keys = sorted({zone for _, zone, _ in triples})
    # Both interpreters read the same fixture files; the child has no ambient zone data either.
    data = {'zones': {key: str(fixture_path(key)) for key in keys}, 'cases': triples}
    result = subprocess.run(
        [sys.executable, '-B', '-W', 'error::DeprecationWarning', '-c', ORACLE],
        cwd=metadata.parents[1], env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONTZPATH': ''},
        input=json.dumps(data), capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    zones = {key: fixture_zone(key) for key in keys}
    ev = evaluator(target)
    for (expr, zone, instant), line in zip(triples, result.stdout.splitlines(), strict=True):
        base = datetime.fromisoformat(instant).astimezone(zones[zone])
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
