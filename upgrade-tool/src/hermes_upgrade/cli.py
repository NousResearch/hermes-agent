"""Offline command line. One installation session owns each invocation."""

import argparse
import json
import os
import sys
import traceback
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from enum import IntEnum
from pathlib import Path
from typing import NoReturn

from hermes_upgrade import RELEASES, __version__, migrations, preflight
from hermes_upgrade.detect import Detection, detect
from hermes_upgrade.engine import probes, runner, versions
from hermes_upgrade.engine.api import Migration, Owed, UpgradeError
from hermes_upgrade.engine.external import ExternalLocation
from hermes_upgrade.engine.home import Installation, discover
from hermes_upgrade.engine.journal import JournalCorruptError
from hermes_upgrade.engine.lock import LockHeldError
from hermes_upgrade.engine.progress import NullReporter, PlainReporter, make_reporter
from hermes_upgrade.engine.recovery import ChangedPathError
from hermes_upgrade.engine.txn import LegacySealError
from hermes_upgrade.passes import registry
from hermes_upgrade.passes.api import Coverage
from hermes_upgrade.passes.plan import PASSES
from hermes_upgrade.preflight import Problem, liveness


class Exit(IntEnum):
    OK = 0
    ROLLED_BACK = 1
    USAGE = 2
    REFUSED = 3
    JOURNAL = 4
    INCOMPLETE = 5
    RECOVER = 6
    INTERNAL = 7
    LEFT_BEHIND = 8


_EXITS = 'Exit codes: ' + '; '.join(
    f'{code} {description}'
    for code, description in {
        Exit.OK: 'done or nothing to do',
        Exit.ROLLED_BACK: 'failed migration rolled back',
        Exit.USAGE: 'usage error',
        Exit.REFUSED: 'preflight refusal',
        Exit.JOURNAL: 'unrecoverable journal',
        Exit.INCOMPLETE: 'incomplete implementation',
        Exit.RECOVER: 'unfinished transaction; run recover',
        Exit.INTERNAL: 'internal error',
        Exit.LEFT_BEHIND: 'completed with data left behind',
    }.items()
)
_PROBES = (
    'Copies of stores with pending journal data are placed here briefly, readable only by the user '
    '(default: system temporary directory, outside the installation).'
)
_ESTIMATE = (
    'Plans use the data as it is now, without simulating earlier migrations. '
    'Needed counts after the first migration are lower bounds.'
)
_ACTION = (
    'This home is still at its old release while the other eligible homes were upgraded. '
    'Repair the named file and run again.'
)
type CoverageSource = Callable[[], Mapping[str, Coverage]]


class Failure(Exception):
    def __init__(self, code: Exit, message: str, *problems: Problem):
        super().__init__(message)
        self.code = code
        self.problems = problems


# Copied from hermes-agent v1.0.2 hermes_constants.py:73-85; changes: parameterize platform.
def platform_home(platform: str) -> Path:
    suffix = os.environ.get('HERMES_DATA_DIR_SUFFIX', '')
    if platform == 'win32':
        local = os.environ.get('LOCALAPPDATA', '').strip()
        base = Path(local) if local else Path.home() / 'AppData' / 'Local'
        return base / ('hermes' + suffix)
    return Path.home() / ('.hermes' + suffix)


# Copied from hermes-agent v1.0.2 hermes_constants.py:298-307; changes: CLI override, no runtime scope.
# Copied from hermes-agent v1.0.2 hermes_constants.py:68-70; changes: inline expansion.
def resolve_home(home: str | None) -> Path:
    value = home if home is not None else os.environ.get('HERMES_HOME', '').strip()
    if home is not None and not home.strip():
        raise Failure(Exit.USAGE, '--home needs a nonempty path')
    if not value:
        return platform_home(sys.platform)
    # Path.expanduser raises on unknown accounts; Hermes keeps the literal path instead.
    return Path(os.path.expanduser(os.path.expandvars(value)))  # noqa: PTH111


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise Failure(Exit.USAGE, f'{self.prog}: {message}; see --help')


def _parser() -> Parser:
    default = (
        '$LOCALAPPDATA/hermes (fallback ~/AppData/Local/hermes)' if sys.platform == 'win32' else '~/.hermes'
    )
    home = f'Installation root (default: $HERMES_HOME, else {default} with $HERMES_DATA_DIR_SUFFIX).'
    parser = Parser(
        prog='hermes-upgrade',
        allow_abbrev=False,
        color=False,
        epilog=_EXITS,
        description=f'Upgrade offline Hermes data. Stop Hermes first. {home} --tmp-dir PATH: {_PROBES}',
    )
    parser.add_argument('--version', action='version', version=f'%(prog)s {__version__}')
    parser.add_argument('--debug', action='store_true', help='include tracebacks on failure')
    commands = parser.add_subparsers(dest='command', required=True)
    for name, help_text in {
        'plan': 'inspect evidence, steps and blockers without writing',
        'run': 'upgrade the root and all profiles',
        'status': 'inspect journal and retained baseline',
        'recover': 'repair an interrupted transaction',
        'rollback': 'restore the retained baseline',
        'finalize': 'permanently discard retained backups',
    }.items():
        sub = commands.add_parser(name, help=help_text, allow_abbrev=False, color=False, epilog=_EXITS)
        sub.add_argument('--home', metavar='PATH', help=home)
        sub.add_argument('--tmp-dir', type=Path, metavar='PATH', help=_PROBES)
        sub.add_argument('--json', action='store_true', help='JSON (JSON Lines for run)')
        sub.add_argument('--debug', action='store_true', default=argparse.SUPPRESS, help='include tracebacks')
        if name in ('plan', 'run'):
            sub.add_argument('--from', dest='source', metavar='V', help='override the starting release')
            sub.add_argument(
                '--to',
                dest='target',
                metavar='V',
                default=RELEASES[-1],
                help='target release (default: %(default)s)',
            )
        if name in ('run', 'recover', 'rollback', 'finalize'):
            sub.add_argument('--assume-stopped', action='store_true', help='skip only liveness checks')
        if name == 'run':
            sub.add_argument('--force-older-data', action='store_true', help='risk unsupported older data')
            sub.add_argument('--no-color', action='store_true', help='use plain progress even on a terminal')
        if name == 'recover':
            sub.add_argument(
                '--rollback', action='store_true', help='undo rather than finish a pending commit'
            )
        if name == 'rollback':
            sub.add_argument('--force', action='store_true', help='discard changes made since the upgrade')
    parser.set_defaults(assume_stopped=False, force_older_data=False, source=None, target=RELEASES[-1])
    return parser


def _installation(home: str | None) -> Installation:
    path = resolve_home(home).absolute()
    for candidate in (path, path.resolve()):
        if candidate.parent.name.casefold() == 'profiles':
            raise Failure(Exit.REFUSED, f'{path} is a profile home; use --home {candidate.parent.parent}')
    if not path.is_dir():
        raise Failure(Exit.REFUSED, f'No installation directory at {path}')
    return discover(path)


def _outside(inst: Installation, directory: Path | None) -> Path:
    try:
        path = probes.outside(inst, directory)
        if not path.is_dir():
            raise ValueError(f'not a directory: {path}')
        return path
    except (ValueError, OSError) as exc:
        raise Failure(Exit.REFUSED, f'--tmp-dir: {exc}') from exc


def _detect(inst: Installation, args: argparse.Namespace, directory: Path) -> Detection:
    # Adapter until detect accepts probe_dir. Scan uses installation.root ONLY as the parent
    # of .upgrade, placing hot-store probes in its sibling directory. Keep all real Home objects.
    scan = replace(inst, root=directory / 'hermes-upgrade-scan')
    return detect(
        scan, from_release=args.source, to_release=args.target, force_older_data=args.force_older_data
    )


def _findings(inst: Installation, evidence: Detection, force: bool) -> list[Problem]:
    """Report refusals with datum paths; force lifts only the supported-floor check."""
    roots = {h.id: h.path for h in inst.homes}
    problems = []
    for code, keys, message, override in (
        (
            'below-floor',
            () if force else evidence.below_floor,
            f'Data older than {RELEASES[0]}.',
            '--force-older-data',
        ),
        ('too-new', evidence.too_new, f'Data newer than {RELEASES[-1]}.', None),
        ('conflict', evidence.conflicts, f'--from {evidence.start} conflicts with the data.', None),
    ):
        if keys:
            paths = tuple(str(roots[home] / path) for home, path in keys)
            problems.append(Problem(code, message, paths, override))
    ambiguous_paths = tuple(dict.fromkeys(
        str(roots[home] / path.partition('#')[0]) for home, path in evidence.ambiguous_stamps
    ))
    if ambiguous_paths:
        diagnostic = next(d.diagnostic for d in evidence.data if d.key in evidence.ambiguous_stamps)
        assert diagnostic is not None
        problems.append(Problem('ambiguous-stamp', diagnostic, ambiguous_paths))
    unusable = tuple(dict.fromkeys(
        str(roots[home] / path.partition('#')[0]) for home, path in evidence.unusable_stamp_structures
    ))
    if unusable:
        problems.append(Problem('unusable-stamp-structure', 'Unusable transcript stamp table; store held.',
                                unusable))
    held_paths = {}
    for datum in evidence.data:
        if datum.key in evidence.unrecognised:
            path = roots[datum.home] / datum.path.partition('#')[0]
            held_paths.setdefault(path, set()).update(datum.unrecognised_objects)
    for path, objects in held_paths.items():
        names = ', '.join(map(repr, sorted(objects)))
        message = f'Unstamped store with unrecognised objects ({names}); store held.'
        problems.append(Problem('unrecognised', message, (str(path),)))
    if evidence.no_evidence:
        problems.append(
            Problem('no-evidence', 'No evidence of a supported Hermes release.', (str(inst.root),))
        )
    return problems


@dataclass(frozen=True)
class Planned:
    source: str
    target: str
    steps: int
    missing_passes: int
    needed: tuple[tuple[str, str], ...]
    counts: dict[str, int]
    held: list[str]
    externals: tuple[ExternalLocation, ...]


def _plan(
    session: runner.Session, evidence: Detection, source: str | None, coverage: CoverageSource
) -> tuple[tuple[Migration, ...], list[Planned]]:
    chain = migrations.between(source or RELEASES[0], evidence.target)
    reports = coverage()
    items = []
    for migration, plan in zip(chain, session.plan(chain, evidence=evidence), strict=True):
        report = reports[migration.target]
        if tuple(s.id for s in migration.steps) != report.implemented_passes:
            raise RuntimeError(f'Pass registry disagrees with migration {migration.target}')
        missing = sum(
            len(session.installation.homes) if PASSES[name].scope == 'each-home' else 1
            for name in report.missing_passes
        )
        counts: Counter[str] = Counter({'needed': 0, 'not-needed': 0, 'level': 0, 'held': 0})
        counts.update(u.reason for u in plan.units)
        needed = tuple((u.home, u.step) for u in plan.units if u.needed)
        items.append(
            Planned(
                plan.source,
                plan.target,
                len(plan.units) + missing,
                len(report.missing_passes),
                needed,
                dict(counts),
                sorted(plan.held),
                plan.externals,
            )
        )
    # A hold must be replayed even if the first needed step is later, or a later step could
    # write to the withheld home. Missing predicates cannot establish that a migration is a no-op.
    start = next(
        (
            i
            for i, item in enumerate(items)
            if source
            or item.held
            or item.needed
            or (item.missing_passes and versions.index_of(item.source) >= versions.index_of(evidence.start))
        ),
        len(items),
    )
    return chain[start:], items[start:]


def _problem(problem: Problem) -> str:
    paths = ', '.join(problem.paths)
    override = f' (override: {problem.overridable_by})' if problem.overridable_by else ''
    return f'{problem.code}: {problem.message}' + (f' {paths}' if paths else '') + override


def _print(text: str, *, error: bool = False) -> None:
    stream = sys.stderr if error else sys.stdout
    line = text.replace('\n', r'\n').replace('\r', r'\r')
    if stream.encoding:
        try:
            line.encode(stream.encoding)
        except UnicodeEncodeError:
            line = line.replace('→', '->').encode(stream.encoding, 'backslashreplace').decode(stream.encoding)
    print(line, file=stream, flush=True)


def _show_plan(
    inst: Installation, evidence: Detection, items: list[Planned], problems: list[Problem], machine: bool
) -> None:
    start = items[0].source if items else evidence.target
    if _held_stores(evidence):
        # Do not advertise a no-op when planning stopped before evaluating predicates.
        start = evidence.start
    if machine:
        print(
            json.dumps(
                {
                    **asdict(evidence),
                    **({'exit_code': int(Exit.REFUSED)} if _held_stores(evidence) else {}),
                    'root': str(inst.root),
                    'homes': [h.id for h in inst.homes],
                    'start': start,
                    'allowed': not problems,
                    'estimate': _ESTIMATE,
                    'migrations': [dict(asdict(m), needed_count=len(m.needed)) for m in items],
                    'problems': [asdict(p) for p in problems],
                }
            )
        )
        return
    _print(f'Installation: {inst.root} (proven floor: {evidence.floor or "unknown"})')
    for home in inst.homes:
        _print(f'{home.id}:')
        for d in evidence.data:
            if d.home == home.id:
                _print(f'  {d.path}: {d.level or d.status}')
    _print(f'Detected: {evidence.detected}; start: {start}; target: {evidence.target}')
    if items:
        _print(_ESTIMATE)
    for m in items:
        counts = ', '.join(f'{count} {key}' for key, count in m.counts.items())
        if m.missing_passes:
            counts = f'{m.missing_passes} passes missing; known units: {counts}'
        _print(f'  {m.source} → {m.target}: {m.steps} steps ({counts})')
        for home in m.held:
            _print(f'    HELD: {home} will not be upgraded.')
        for home, step in m.needed:
            _print(f'    {home}: {step}')
        for entry in m.externals:
            _print(f'    External {entry.id}: {entry.description}')
            for i, location in enumerate(entry.locations):
                _print(f'      {"write" if i == 0 else "read only"}: {location}')
    for message in evidence.information:
        _print(message)
    for p in problems:
        _print(_problem(p))
    if not problems:
        if any(m.held for m in items):
            _print('Only eligible homes can proceed. Repair the held homes and run again.')
        else:
            _print('No blockers detected. Keep Hermes stopped.' if items else 'Nothing to do.')


def _check_write(inst: Installation) -> None:
    if problems := preflight.writability(inst):
        raise Failure(Exit.REFUSED, 'Cannot write installation', *problems)


def _upgrade(
    session: runner.Session,
    args: argparse.Namespace,
    coverage: CoverageSource,
    evidence: Detection,
    recovered: tuple[Owed, ...],
    writable: bool,
) -> Exit:
    inst = session.installation
    findings = _findings(inst, evidence, args.force_older_data)
    if (findings and args.command == 'run') or _held_stores(evidence):
        # Do not evaluate conversion predicates on unsupported input. Still collect all refusals.
        chain, items = migrations.between(evidence.start, evidence.target), []
    else:
        chain, items = _plan(session, evidence, args.source, coverage)
    external_files = () if _held_stores(evidence) else (
        entry for migration in chain for entry in session.externals(migration)
    )
    problems = preflight.check_all(
        inst,
        required_capabilities=preflight.required_capabilities(chain),
        assume_stopped=args.assume_stopped,
        probe_dir=session.probe_dir,
        external_files=external_files,
    )
    problems.extend(findings)
    if args.command == 'run' and problems:
        raise Failure(Exit.REFUSED, 'Preflight refused', *problems)
    for item in items:
        if item.missing_passes:
            problems.append(
                Problem(
                    'incomplete', f'{item.source} → {item.target}: {item.missing_passes} passes missing.', ()
                )
            )
            break
    if args.command == 'plan':
        _show_plan(inst, evidence, items, problems, args.json)
        return Exit.REFUSED if _held_stores(evidence) else Exit.OK
    if problems:
        raise Failure(Exit.INCOMPLETE, 'Incomplete implementation', *problems)
    if not writable:
        raise Failure(Exit.REFUSED, 'Installation changed during inspection; retry the command.')
    _check_write(inst)
    start = chain[0].source if chain else evidence.target
    skipped = migrations.between(args.source or RELEASES[0], start)
    notices = session.evaluate_notices(skipped, evidence=evidence)
    reporter = _Report(args, recovered + notices)
    if chain:
        result = session.run(chain, reporter=reporter, evidence=evidence)
        owed = result.owed
    else:
        if not args.json:
            _print('Nothing to do.')
        reporter.run_finished(0, 0, ())
        owed = ()
    status = session.status()
    entries = _sections(_invocation_owed((*recovered, *notices, *owed)))
    code = _completion(entries)
    backups = str(inst.root / '.upgrade') if status.committed else None
    if args.json:
        print(
            json.dumps(
                {
                    'event': 'summary',
                    'backups': backups,
                    'not_upgraded': evidence.below_floor,
                    'baseline_size': status.baseline_size,
                    'backup_locations': _locations(status),
                    'complete': code == Exit.OK,
                    'exit_code': code,
                    **entries,
                }
            )
        )
    else:
        for home, path in evidence.below_floor:
            _print(f'Not upgraded (below floor): {home}: {path}')
        if backups:
            _print(
                f'Retained baseline: {backups} ({status.baseline_size} bytes). See status for paths. '
                'rollback restores the baseline; finalize removes backups.'
            )
    return code


type Sections = dict[str, list[dict[str, str]]]


def _owed_id(entry: Owed) -> str | None:
    """Bridge to H1 without guessing IDs in older engines or legacy records."""
    return getattr(entry, 'id', None)


def _owed_member(entry: Owed) -> str | None:
    """The member key of an engine notice identity (notice id, home, member), when one is carried."""
    identity = getattr(entry, 'identity', None)
    return identity[2] if identity else None


def _invocation_owed(owed: Sequence[Owed]) -> tuple[Owed, ...]:
    """Coalesce only explicit identities, leaving unidentified rows in original order.

    One row per home and id for the whole invocation, the first pair's; rows the engine
    identifies by member stay one per member.
    """
    seen: set[tuple[str, str, str | None]] = set()
    result = []
    for entry in owed:
        id = _owed_id(entry)
        if id is not None:
            key = entry.home, id, _owed_member(entry)
            if key in seen:
                continue
            seen.add(key)
        result.append(entry)
    return tuple(result)


def _sections(owed: Sequence[Owed]) -> Sections:
    sections: Sections = {'notices': [], 'damaged': [], 'held': []}
    groups = {}
    for entry in owed:
        groups.setdefault((entry.migration, entry.home), []).append(entry)
    for group in groups.values():
        for entry in group:
            key = entry.kind if entry.kind in ('held', 'damaged') else 'notices'
            row = asdict(entry)
            row.pop('identity')
            if key == 'held':
                row['action'] = _ACTION
            sections[key].append(row)
    return sections


def _completion(entries: Sections) -> Exit:
    return Exit.LEFT_BEHIND if entries['damaged'] or entries['held'] else Exit.OK


def _show_sections(entries: Sections) -> None:
    for key, title in [
        ('notices', 'NOTICES — work for Hermes'),
        ('damaged', 'DAMAGED — input left unchanged'),
        ('held', 'HELD — homes not upgraded'),
    ]:
        if not entries[key]:
            continue
        _print(title)
        previous = None
        for row in entries[key]:
            if row['migration'] != previous:
                previous = row['migration']
                _print(f'  {previous}:')
            kind = f'{row["kind"]}: ' if key == 'notices' else ''
            _print(f'    {row["home"]}: {kind}{row["message"]}')
            if key == 'held':
                _print(f'      {row["action"]}')
    if _completion(entries):
        _print('Installation NOT fully upgraded: data left behind.')


class _Report:
    """Keep the engine progress protocol, but separate each kind of outstanding work."""

    def __init__(self, args: argparse.Namespace, notices: tuple[Owed, ...]):
        self.machine = args.json
        self.renderer = (
            PlainReporter(sys.stdout)
            if args.no_color and not args.json
            else make_reporter(sys.stdout, json=args.json)
        )
        self.notices = notices
        self.run_started = self.renderer.run_started
        self.migration_started = self.renderer.migration_started
        self.step_started = self.renderer.step_started
        self.step_progress = self.renderer.step_progress
        self.step_finished = self.renderer.step_finished
        self.committing = self.renderer.committing
        self.migration_committed = self.renderer.migration_committed
        self.recovered = self.renderer.recovered

    def migration_failed(self, index: int, total: int, error: str) -> None:
        if self.machine:
            self.renderer.migration_failed(index, total, error)

    def run_finished(self, completed: int, total: int, owed: Sequence[Owed]) -> None:
        combined = _invocation_owed((*self.notices, *owed))
        self.renderer.run_finished(completed, total, combined if self.machine else ())
        if not self.machine:
            _show_sections(_sections(combined))


def _locations(status: runner.Status) -> list[str]:
    return [str(path) for path in status.backup_locations]


def _status(status: runner.Status, machine: bool) -> None:
    if machine:
        print(json.dumps({**asdict(status), 'backup_locations': _locations(status)}))
        return
    _print(f'Retained baseline: {status.baseline_size} bytes, {len(status.committed)} migrations')
    for source, target in status.committed:
        _print(f'  {source} → {target}')
    for path in status.backup_locations:
        _print(f'  Backup: {path}')
    for path in status.external_files:
        _print(f'  External: {path}')
    if status.pending:
        _print(f'Unfinished transaction {status.pending}; run recover.')


def _show_skipped_externals(paths: tuple[str, ...]) -> None:
    for path in paths:
        _print(f'External left unchanged: {path} (changed or removed since upgrade)')


def _maintenance(
    session: runner.Session,
    args: argparse.Namespace,
    status: runner.Status,
    recovered: runner.RecoveryOutcome | None,
    *, resumed_external_rollback: bool,
) -> Exit:
    if args.command == 'recover':
        if recovered is None:
            recovered = session.recover(rollback=args.rollback, reporter=NullReporter())
        entries = _sections(recovered.owed if recovered and recovered.owed else ())
        code = _completion(entries)
        if args.json:
            data = asdict(recovered) if recovered else {'outcome': 'nothing-to-do'}
            print(json.dumps({**data, **entries, 'complete': code == Exit.OK, 'exit_code': code}))
        elif not recovered:
            _print('Nothing to recover.')
        return code
    restore = args.command == 'rollback'
    # Maintenance has a journaled write set. The recursive run probe can
    # neither describe that set nor test it through a journal-owned seal.
    paths = _locations(status)
    if not args.json and not restore:
        _show_backups('Removing', status.baseline_size, paths)
    skipped: tuple[str, ...] = ()
    if restore:
        if not resumed_external_rollback:
            # Checked inside the rollback, after validation, while its own seals are open.
            skipped = session.rollback(
                force=args.force, reporter=NullReporter(),
                ready=lambda: _require_stopped(session, args, 'rollback'))
        if recovered:
            skipped = tuple(sorted(set(skipped) | set(recovered.skipped_externals)))
        outcome, message = 'rolled-back', 'Baseline restored.'
        if not args.json:
            # Only after the undo: a refused rollback must not claim to be restoring.
            _show_backups('Restored from', status.baseline_size, paths)
    else:
        session.finalize()
        outcome, message = 'finalized', 'Backups removed; rollback is no longer available.'
    if args.json:
        print(
            json.dumps(
                {
                    'outcome': outcome,
                    'recovery': asdict(recovered) if recovered else None,
                    'backup_locations': paths,
                    'baseline_size': status.baseline_size,
                    **({'skipped_externals': skipped} if restore else {}),
                }
            )
        )
    else:
        if not recovered:
            _show_skipped_externals(skipped)
        else:
            _show_skipped_externals(tuple(p for p in skipped if p not in recovered.skipped_externals))
        _print(message)
    return Exit.OK


def _show_backups(action: str, size: int, paths) -> None:
    _print(f'{action} retained backups ({size} bytes):')
    for path in paths:
        _print(f'  {path}')


def _require_stopped(session: runner.Session, args: argparse.Namespace, action: str) -> None:
    """One liveness gate for every command that writes user data; an unreadable place is inconclusive.

    A known record or lock path inside a journal-owned seal is inconclusive too: only rollback opens
    its seals for inspection (``ready``). Every call checks afresh: a recovery in between can change
    what is visible (an opened seal, a completed rename), so no earlier result is reused.
    """
    if getattr(args, 'assume_stopped', False):
        return
    # A seal rollback has opened for inspection no longer has its sealed mode and is walked normally.
    problems = liveness.check(session.installation, probe_dir=session.probe_dir,
                              sealed=session.sealed_directories())
    if problems:
        raise Failure(Exit.REFUSED, f'Stop Hermes before {action}', *problems)


def _held_stores(evidence: Detection) -> bool:
    return bool(evidence.ambiguous_stamps or evidence.unrecognised or evidence.unusable_stamp_structures)


def _recognized(evidence: Detection) -> bool:
    return not evidence.no_evidence or _held_stores(evidence) or bool(
        evidence.below_floor or evidence.too_new
    )


def _needs_writer(
    inst: Installation, args: argparse.Namespace, directory: Path, coverage: CoverageSource
) -> bool:
    # Creating the lock itself changes a pristine tree. A read-only look can rule out a write,
    # never authorize one. Recheck all decisions inside the single invocation session.
    if args.command in ('plan', 'status'):
        return False
    if (inst.root / '.upgrade/journal.jsonl').exists():
        return True
    evidence = _detect(inst, args, directory)
    if not _recognized(evidence):
        return False
    if args.command == 'run':
        if _held_stores(evidence):
            return False
        reports = coverage()
        return not any(
            reports[m.target].missing_passes for m in migrations.between(evidence.start, evidence.target)
        )
    return True


def _locked(
    session: runner.Session, args: argparse.Namespace, coverage: CoverageSource, writable: bool
) -> Exit:
    inst = session.installation = discover(session.installation.root)
    directory = _outside(inst, session.probe_dir)
    status = session.status()
    if args.command == 'status' and (status.pending or status.committed):
        _status(status, args.json)
        return Exit.OK
    recovered = None
    resumed_external_rollback = False
    if status.pending:
        if not writable:
            raise runner.RecoveryRequiredError('Unfinished transaction')
        # Completing or undoing a publication writes user data like run and rollback do:
        # the application must be stopped before, not after, that write.
        _require_stopped(session, args, 'recovering the unfinished upgrade')
        had_external_baseline = bool(status.external_files)
        recovered = session.recover(rollback=getattr(args, 'rollback', False), reporter=NullReporter())
        inst = session.installation = discover(inst.root)
        directory = _outside(inst, directory)
        status = session.status()
        resumed_external_rollback = had_external_baseline and not status.committed
        if recovered and args.json and args.command == 'run':
            print(json.dumps({'event': 'recovered', **asdict(recovered)}))
        elif recovered and not args.json:
            PlainReporter(sys.stdout).recovered(recovered.source, recovered.target, recovered.outcome)
            _show_skipped_externals(recovered.skipped_externals)
            if recovered.owed is None:
                _print('Older journal: owed work unknown.')
            elif args.command != 'run':
                _show_sections(_sections(recovered.owed))
    if args.command in ('plan', 'run') or not (recovered or status.committed):
        evidence = _detect(inst, args, directory)
        if not _recognized(evidence):
            raise Failure(
                Exit.REFUSED,
                f'Not a recognized Hermes installation: {inst.root}',
                *_findings(inst, evidence, args.force_older_data),
            )
        if args.command in ('plan', 'run'):
            owed = recovered.owed if recovered else ()
            return _upgrade(session, args, coverage, evidence, owed or (), writable)
    if args.command == 'status':
        _status(status, args.json)
        return Exit.OK
    if not writable:
        raise Failure(Exit.REFUSED, 'Installation changed during inspection; retry the command.')
    return _maintenance(session, args, status, recovered, resumed_external_rollback=resumed_external_rollback)


def _dispatch(args: argparse.Namespace, coverage: CoverageSource) -> Exit:
    try:
        versions.chain_between(RELEASES[0] if args.source is None else args.source, args.target)
    except UpgradeError as exc:
        raise Failure(Exit.USAGE, str(exc)) from exc
    inst = _installation(args.home)
    directory = _outside(inst, args.tmp_dir)
    if args.command in ('plan', 'run') and not (inst.root / '.upgrade/journal.jsonl').exists():
        evidence = _detect(inst, args, directory)
        if _held_stores(evidence):
            # With no journal, a refusal needs neither a session nor a writer. Preserve the
            # locked path when there may be pending recovery or a corrupt journal to diagnose.
            problems = _findings(inst, evidence, args.force_older_data)
            if args.command == 'plan':
                _show_plan(inst, evidence, [], problems, args.json)
                return Exit.REFUSED
            raise Failure(Exit.REFUSED, 'Preflight refused', *problems)
    writable = _needs_writer(inst, args, directory, coverage)
    with runner.session(inst, create=writable, probe_dir=directory) as session:
        return _locked(session, args, coverage, writable)


def _failure(exc: Exception) -> Failure:
    if isinstance(exc, Failure):
        return exc
    if isinstance(exc, runner.MigrationRolledBackError):
        return Failure(Exit.ROLLED_BACK, f'{exc}; earlier commits remain.')
    if isinstance(exc, runner.RecoveryRequiredError):
        if isinstance(exc.__cause__, LegacySealError):
            return Failure(Exit.RECOVER, str(exc))
        return Failure(Exit.RECOVER,
                       f'{exc}; run recover to retry, or recover --rollback to undo the unfinished pair.')
    if isinstance(exc, runner.NoBaselineError):
        return Failure(Exit.REFUSED, 'No retained baseline; rollback is unavailable after finalize.')
    if isinstance(exc, ChangedPathError):
        return Failure(Exit.REFUSED, f'{exc}; --force discards later changes.')
    if isinstance(exc, JournalCorruptError):
        return Failure(Exit.JOURNAL, f'Unrecoverable journal: {exc}')
    if isinstance(exc, LockHeldError):
        return Failure(Exit.REFUSED, f'Upgrade lock held: {exc}')
    if isinstance(exc, (PermissionError, FileNotFoundError, UpgradeError)):
        return Failure(Exit.REFUSED, str(exc))
    return Failure(Exit.INTERNAL, f'{type(exc).__name__}: {exc}')


def main(argv: Sequence[str] | None = None, *, coverage: CoverageSource = registry.coverage) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        return _dispatch(_parser().parse_args(args), coverage)
    except SystemExit as exc:  # argparse help/version
        return int(exc.code or 0)
    except Exception as exc:
        if '--debug' in args:
            traceback.print_exc()
        failure = _failure(exc)
        if '--json' in args:
            print(
                json.dumps(
                    {
                        'event': 'error',
                        'exit_code': failure.code,
                        'error': str(failure),
                        'problems': [asdict(p) for p in failure.problems],
                    }
                )
            )
        elif failure.problems:
            for problem in failure.problems:
                _print(_problem(problem), error=True)
        else:
            _print(str(failure), error=True)
        return failure.code
