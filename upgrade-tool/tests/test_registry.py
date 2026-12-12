"""The registry is a bijection between adjacent releases and migration packages."""

from dataclasses import replace
from pathlib import Path

import pytest

from hermes_upgrade import RELEASES, migrations
from hermes_upgrade.engine import versions
from hermes_upgrade.engine.api import Marker, Step, UpgradeError


def test_only_complete_steps() -> None:
    from hermes_upgrade.passes import plan
    from hermes_upgrade.passes.registry import coverage, notices

    reports = coverage()
    assert tuple(reports) == RELEASES[1:]
    for migration in migrations.MIGRATIONS:
        report = reports[migration.target]
        planned = plan.PLANS[migration.target]
        assert tuple(n.id for n in migration.notices) == tuple(n.id for n in notices(migration.target))
        assert tuple(step.id for step in migration.steps) == report.implemented_passes
        assert set(report.implemented_passes + report.missing_passes) == set(planned)
        assert set(report.implemented_slots + report.missing_slots) == {
            slot for slots in planned.values() for slot in slots
        }
        for step in migration.steps:
            assert set(planned[step.id]).isdisjoint(report.missing_slots)


def test_complete(pytestconfig: pytest.Config) -> None:
    from hermes_upgrade.passes.registry import coverage

    if not pytestconfig.getoption('--complete'):
        pytest.skip('use --complete for the release gate')
    for target, report in coverage().items():
        assert not report.missing_slots, (target, report.missing_slots)
        assert not report.missing_passes, (target, report.missing_passes)


def test_chain() -> None:
    assert versions.parse('v0.22.0') == (0, 22, 0)
    assert tuple(a for a, _ in versions.pairs()) == RELEASES[:-1]
    assert tuple(b for _, b in versions.pairs()) == RELEASES[1:]
    for i, release in enumerate(RELEASES):
        assert versions.index_of('v' + release) == i
        assert versions.is_supported(release)
        assert versions.successor(release) == next(iter(RELEASES[i + 1:]), None)
        for j in range(i, len(RELEASES)):
            assert versions.chain_between(release, RELEASES[j]) == versions.pairs()[i:j]
            assert migrations.between(release, RELEASES[j]) == migrations.MIGRATIONS[i:j]
    with pytest.raises(UpgradeError):
        migrations.between(RELEASES[-1], RELEASES[0])
    with pytest.raises(UpgradeError, match=r'0\.20\.0.*1\.0\.2'):
        versions.index_of('9.9.9')
    assert not versions.is_supported('9.9.9')
    for invalid in ('v', ' 1.0.0', '1.0', '01.2.3', '1.2.3\n', '\u0661.2.3', '1.2.3-rc1'):
        with pytest.raises(UpgradeError):
            versions.parse(invalid)
        assert not versions.is_supported(invalid)


def test_registry_matches_disk() -> None:
    migrations.validate()
    root = Path(migrations.__file__).parent
    assert {p.parent.name for p in root.glob('*/__init__.py')} == {
        versions.package_name(m.source, m.target) for m in migrations.MIGRATIONS
    }
    assert versions.pair_id('v0.22.0', '0.22.2') == '0.22.0__0.22.2'
    assert RELEASES[0] == '0.20.0' and RELEASES[-1] == '1.0.2'
    assert len(migrations.MIGRATIONS) == len(RELEASES) - 1 == 32


def test_invalid_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    first, *rest = migrations.MIGRATIONS
    step = Step('s', 'title', 'root', lambda _: True, lambda _: None)
    marker = Marker('m', 'description', 'each-home', lambda _: False)
    for invalid in (tuple(rest), tuple(reversed(migrations.MIGRATIONS)), *((m, *rest) for m in (
        replace(first, source='0.0.0'), replace(first, steps=(step, step)),
        replace(first, markers=(marker, marker)), replace(first, steps=(replace(step, scope='home'),)),
        replace(first, markers=(replace(marker, scope='home'),)),
    ))):
        monkeypatch.setattr(migrations, 'MIGRATIONS', invalid)
        with pytest.raises(UpgradeError):
            migrations.validate()


def test_chain_follows_data_order_around_the_0_22_1_anomaly() -> None:
    """0.22.2 was cut from the older release branch, so its data precedes 0.22.1's. Do not sort."""
    start = RELEASES.index('0.22.0')
    assert RELEASES[start:start + 4] == ('0.22.0', '0.22.2', '0.22.1', '0.22.3')
    assert versions.pairs()[start:start + 3] == (
        ('0.22.0', '0.22.2'), ('0.22.2', '0.22.1'), ('0.22.1', '0.22.3'),
    )
    anomaly = migrations.MIGRATIONS[start:start + 3]
    assert [versions.package_name(m.source, m.target) for m in anomaly] == [
        'm_0_22_0__0_22_2', 'm_0_22_2__0_22_1', 'm_0_22_1__0_22_3',
    ]
    assert versions.successor('0.22.2') == '0.22.1'
    assert versions.chain_between('0.22.2', '0.22.3') == (('0.22.2', '0.22.1'), ('0.22.1', '0.22.3'))
    with pytest.raises(UpgradeError, match=r'0\.22\.2 comes before 0\.22\.1'):
        versions.chain_between('0.22.1', '0.22.2')


def test_git_tags() -> None:
    from hermes_upgrade import git_tag

    assert git_tag('0.20.0') == 'v2026.8.3' and git_tag('0.20.3') == 'v2026.8.16.2'
    assert git_tag('0.21.5') == 'v2026.9.24' and git_tag('0.21.6') == 'v0.21.6'
    assert git_tag('1.0.2') == 'v1.0.2'
    with pytest.raises(ValueError):
        git_tag('0.19.1')
