"""The complete ordered migration registry."""

from hermes_upgrade.engine import versions
from hermes_upgrade.engine.api import Migration, UpgradeError
from hermes_upgrade.migrations import (
    m_0_22_0__0_22_2,
    m_0_22_1__0_22_3,
    m_0_22_2__0_22_1,
    m_0_22_3__0_22_4,
    m_0_22_4__0_22_5,
    m_0_22_5__0_22_6,
    m_0_22_6__0_22_7,
    m_0_22_7__0_23_0,
    m_0_23_0__0_23_1,
    m_0_23_1__0_23_2,
    m_0_23_2__0_23_3,
    m_0_23_3__0_23_4,
    m_0_23_4__0_23_5,
    m_0_23_5__0_23_6,
    m_0_23_6__1_0_0,
    m_1_0_0__1_0_1,
    m_1_0_1__1_0_2,
)

_PACKAGES = (
    m_0_22_0__0_22_2, m_0_22_2__0_22_1, m_0_22_1__0_22_3, m_0_22_3__0_22_4, m_0_22_4__0_22_5,
    m_0_22_5__0_22_6, m_0_22_6__0_22_7, m_0_22_7__0_23_0, m_0_23_0__0_23_1, m_0_23_1__0_23_2,
    m_0_23_2__0_23_3, m_0_23_3__0_23_4, m_0_23_4__0_23_5, m_0_23_5__0_23_6, m_0_23_6__1_0_0,
    m_1_0_0__1_0_1, m_1_0_1__1_0_2,
)
MIGRATIONS: tuple[Migration, ...] = tuple(package.MIGRATION for package in _PACKAGES)


def between(source: str, target: str) -> tuple[Migration, ...]:
    chain = versions.chain_between(source, target)
    start = versions.index_of(source)
    return MIGRATIONS[start:start + len(chain)]


def validate() -> None:
    pairs = versions.pairs()
    if len(MIGRATIONS) != len(pairs) or len(_PACKAGES) != len(pairs):
        raise UpgradeError('Expected exactly one migration per release pair')
    for migration, package, pair in zip(MIGRATIONS, _PACKAGES, pairs, strict=True):
        if package.__name__ != f'{__name__}.{versions.package_name(*pair)}' or (
            migration.source, migration.target
        ) != pair:
            raise UpgradeError(f'{package.__name__}: expected migration {pair}')
        for kind, members in [('step', migration.steps), ('marker', migration.markers)]:
            seen: set[str] = set()
            for member in members:
                if member.id in seen:
                    raise UpgradeError(f'{pair}: duplicate {kind} id {member.id!r}')
                if member.scope not in ('root', 'each-home'):
                    raise UpgradeError(f'{pair}: invalid {kind} scope {member.scope!r}')
                seen.add(member.id)
