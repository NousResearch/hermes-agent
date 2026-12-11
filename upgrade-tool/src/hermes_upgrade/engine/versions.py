"""Release spelling and traversal of the upgrade chain, whose order is ``RELEASES`` (data order)."""

import re
from itertools import pairwise

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import UpgradeError

_COMPONENT = r'(0|[1-9][0-9]*)'
_VERSION = re.compile('v?' + r'\.'.join([_COMPONENT] * 3))


def parse(release: str) -> tuple[int, int, int]:
    if not isinstance(release, str) or not (match := _VERSION.fullmatch(release)):
        raise UpgradeError(f'Expected an X.Y.Z release, got {release!r}')
    try:
        return int(match[1]), int(match[2]), int(match[3])
    except ValueError as exc:
        raise UpgradeError(f'Release component too large: {release!r}') from exc


def index_of(release: str) -> int:
    if is_supported(release):
        return RELEASES.index(release.removeprefix('v'))
    raise UpgradeError(f'Unsupported release {release!r}; supported range: {RELEASES[0]} .. {RELEASES[-1]}')


def is_supported(release: str) -> bool:
    return isinstance(release, str) and release.removeprefix('v') in RELEASES


def successor(release: str) -> str | None:
    i = index_of(release) + 1
    return RELEASES[i] if i < len(RELEASES) else None


def pairs() -> tuple[tuple[str, str], ...]:
    # RELEASES is in data order, which is not version-number order around 0.22.1 / 0.22.2.
    for release in RELEASES:
        parse(release)
    if len(set(RELEASES)) != len(RELEASES):
        raise UpgradeError('RELEASES must not repeat a release')
    return tuple(pairwise(RELEASES))


def chain_between(source: str, target: str) -> tuple[tuple[str, str], ...]:
    start, end = index_of(source), index_of(target)
    if start > end:
        raise UpgradeError(
            f'{target} comes before {source} in the upgrade chain: ' + ' -> '.join(RELEASES)
        )
    return pairs()[start:end]


def pair_id(source: str, target: str) -> str:
    return f'{RELEASES[index_of(source)]}__{RELEASES[index_of(target)]}'


def package_name(source: str, target: str) -> str:
    return 'm_' + pair_id(source, target).replace('.', '_')
