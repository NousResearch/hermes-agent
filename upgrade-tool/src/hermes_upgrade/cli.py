"""Offline command line. Inspect without opening a writable engine workspace."""

import argparse
import json
import os
import sys
import traceback
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from enum import IntEnum
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NoReturn

from hermes_upgrade import RELEASES, __version__, migrations
from hermes_upgrade.detect import Detection, detect
from hermes_upgrade.engine import runner, versions
from hermes_upgrade.engine.api import Migration, Owed, UpgradeError
from hermes_upgrade.engine.home import Installation, ReadOnlyViews, View, discover
from hermes_upgrade.engine.journal import JournalCorruptError
from hermes_upgrade.engine.lock import LockHeldError
from hermes_upgrade.engine.progress import NullReporter, PlainReporter, make_reporter
from hermes_upgrade.engine.recovery import ChangedPathError
from hermes_upgrade.engine.txn import Context
from hermes_upgrade.passes import registry
from hermes_upgrade.passes.api import Coverage
from hermes_upgrade.passes.plan import PASSES
from hermes_upgrade.preflight import Problem, check_all, liveness


class Exit(IntEnum):
    OK = 0
    ROLLED_BACK = 1
    USAGE = 2
    REFUSED = 3
    JOURNAL = 4
    INCOMPLETE = 5
    RECOVER = 6
    INTERNAL = 7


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
    }.items()
)
_CAPABILITIES = frozenset({'json', 'fts5', 'trigram', 'writable-schema'})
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
    default = '$LOCALAPPDATA/hermes (fallback ~/AppData/Local/hermes)' if sys.platform == 'win32' else (
        '~/.hermes'
    )
    home = f'Installation root (default: $HERMES_HOME, else {default} with $HERMES_DATA_DIR_SUFFIX).'
    parser = Parser(
        prog='hermes-upgrade',
        allow_abbrev=False,
        color=False,
        epilog=_EXITS,
        description=f'Upgrade offline Hermes data. Stop Hermes first. {home}',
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
        if name == 'run':
            sub.add_argument('--assume-stopped', action='store_true', help='skip only liveness checks')
            sub.add_argument('--force-older-data', action='store_true', help='risk unsupported older data')
            sub.add_argument('--no-color', action='store_true', help='use plain progress even on a terminal')
        if name == 'recover':
            sub.add_argument(
                '--rollback', action='store_true', help='undo rather than finish a pending commit'
            )
        if name == 'rollback':
            sub.add_argument('--force', action='store_true', help='discard changes made since the upgrade')
    parser.set_defaults(assume_stopped=False, force_older_data=False)
    return parser


def _installation(home: str | None) -> Installation:
    path = resolve_home(home).absolute()
    for candidate in (path, path.resolve()):
        if candidate.parent.name.casefold() == 'profiles':
            raise Failure(Exit.REFUSED, f'{path} is a profile home; use --home {candidate.parent.parent}')
    if not path.is_dir():
        raise Failure(Exit.REFUSED, f'No installation directory at {path}')
    return discover(path)


def _preflight(inst: Installation, args: argparse.Namespace) -> list[Problem]:
    # Adapter: migrations don't yet declare the SQLite capabilities they require.
    problems = check_all(inst, required_capabilities=_CAPABILITIES, assume_stopped=args.assume_stopped)
    work = inst.root / '.upgrade'
    paths = [h.path for h in inst.homes] + [work, work / 'journal.jsonl', work / 'lock']
    blocked = tuple(str(p) for p in paths if p.exists() and not os.access(p, os.W_OK))
    if blocked:
        problems.append(Problem('not-writable', 'Installation is not writable.', blocked))
    return problems


def _findings(inst: Installation, evidence: Detection, force: bool) -> list[Problem]:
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


# Adapter until the runner exposes read-only unit planning. Keep any hot-store probes outside
# the installation; readonly_views() otherwise creates .upgrade/probe even during a dry run.
def _views(inst: Installation, stack: ExitStack) -> ReadOnlyViews:
    if inst.root.parent == inst.root:
        raise Failure(Exit.REFUSED, 'Cannot place read-only probes outside a filesystem root')
    tmp = stack.enter_context(TemporaryDirectory(dir=inst.root.parent))
    return stack.enter_context(ReadOnlyViews(View(h, Path(tmp)) for h in inst.homes))


def _inspect(inst: Installation, migration: Migration, evidence: Detection, coverage: Coverage) -> Planned:
    total = sum(
        len(inst.homes) if PASSES[name].scope == 'each-home' else 1 for name in coverage.missing_passes
    )
    needed = []
    if tuple(s.id for s in migration.steps) != coverage.implemented_passes:
        raise RuntimeError(f'Pass registry disagrees with migration {migration.target}')
    with ExitStack() as stack:
        views = _views(inst, stack) if migration.steps else ()
        for step in migration.steps:
            for view in views if step.scope == 'each-home' else views[:1]:
                total += 1
                if step.datum and evidence.later_than(view.id, step.datum, migration.target):
                    continue
                ctx = Context(
                    view,
                    views,
                    migration.source,
                    migration.target,
                    evidence,
                    NullReporter().step_progress,
                    None,
                )
                if step.needed(ctx):
                    needed.append((view.id, step.id))
    return Planned(migration.source, migration.target, total, len(coverage.missing_passes), tuple(needed))


def _plan(
    inst: Installation, evidence: Detection, source: str | None, coverage: CoverageSource
) -> tuple[tuple[Migration, ...], list[Planned]]:
    chain = migrations.between(source or RELEASES[0], evidence.target)
    reports = coverage()
    items = [_inspect(inst, m, evidence, reports[m.target]) for m in chain]
    # Missing predicates cannot prove a no-op. Use the detector's conservative start in that case,
    # but include earlier work found by any implemented predicate (even for an undated datum).
    start = next(
        (
            i
            for i, item in enumerate(items)
            if source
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
        line = line.encode(stream.encoding, 'backslashreplace').decode(stream.encoding)
    print(line, file=stream)


def _show_plan(
    inst: Installation, evidence: Detection, items: list[Planned], problems: list[Problem], machine: bool
) -> None:
    start = items[0].source if items else evidence.target
    if machine:
        print(
            json.dumps(
                {
                    **asdict(evidence),
                    'root': str(inst.root),
                    'homes': [h.id for h in inst.homes],
                    'start': start,
                    'allowed': not problems,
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
    for m in items:
        count = (
            f'{len(m.needed)} known needed, {m.missing_passes} passes missing'
            if m.missing_passes
            else (f'{len(m.needed)} needed')
        )
        _print(f'  {m.source} → {m.target}: {m.steps} steps ({count})')
        for home, step in m.needed:
            _print(f'    {home}: {step}')
    for p in problems:
        _print(_problem(p))
    if not problems:
        _print('No blockers detected. Keep Hermes stopped.' if items else 'Nothing to do.')


def _upgrade(inst: Installation, args: argparse.Namespace, coverage: CoverageSource) -> None:
    problems = _preflight(inst, args)
    evidence = detect(
        inst, from_release=args.source, to_release=args.target, force_older_data=args.force_older_data
    )
    problems.extend(_findings(inst, evidence, args.force_older_data))
    if evidence.no_evidence and not (evidence.below_floor or evidence.too_new):
        raise Failure(Exit.REFUSED, f'Not a recognized Hermes installation: {inst.root}', *problems)
    if problems and args.command == 'run':
        raise Failure(Exit.REFUSED, 'Preflight refused', *problems)
    chain, items = _plan(inst, evidence, args.source, coverage)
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
    elif problems:
        raise Failure(Exit.INCOMPLETE, 'Incomplete implementation', *problems)
    else:
        _run(inst, args, evidence, chain)


def _notices(inst: Installation, evidence: Detection, skipped: Sequence[Migration]) -> tuple[Owed, ...]:
    # Adapter for migrations omitted by automatic start selection. The engine already evaluates
    # notices on every submitted migration, but has no read-only notice-only entry point.
    owed = []
    with ExitStack() as stack:
        views = _views(inst, stack) if any(m.notices for m in skipped) else ()
        for m in skipped:
            for notice in m.notices:
                for home in views if notice.scope == 'each-home' else views[:1]:
                    ctx = Context(
                        home, views, m.source, m.target, evidence, NullReporter().step_progress, None
                    )
                    if notice.entries:
                        entries = notice.entries(ctx)
                    elif notice.applies and notice.applies(home):
                        entries = [(notice.kind, notice.message)]
                    else:
                        continue
                    owed.extend(Owed(versions.pair_id(m.source, m.target), home.id, k, v) for k, v in entries)
    return tuple(dict.fromkeys(owed))


class _Report:
    """Adapter: distinguish a failed migration from an engine error and group the final obligations."""

    def __init__(self, args: argparse.Namespace, notices: tuple[Owed, ...]):
        self.machine = args.json
        self.renderer = (
            PlainReporter(sys.stdout)
            if args.no_color and not args.json
            else make_reporter(sys.stdout, json=args.json)
        )
        self.notices = notices
        self.failed = False
        self.run_started = self.renderer.run_started
        self.migration_started = self.renderer.migration_started
        self.step_started = self.renderer.step_started
        self.step_progress = self.renderer.step_progress
        self.step_finished = self.renderer.step_finished
        self.committing = self.renderer.committing
        self.migration_committed = self.renderer.migration_committed
        self.recovered = self.renderer.recovered

    def migration_failed(self, index: int, total: int, error: str) -> None:
        self.failed = True
        if self.machine:
            self.renderer.migration_failed(index, total, error)

    def run_finished(self, completed: int, total: int, owed: Sequence[Owed]) -> None:
        groups = {}
        for entry in dict.fromkeys((*self.notices, *owed)):
            groups.setdefault((entry.migration, entry.home), []).append(entry)
        self.renderer.run_finished(completed, total, [item for group in groups.values() for item in group])


def _run(
    inst: Installation, args: argparse.Namespace, evidence: Detection, chain: Sequence[Migration]
) -> None:
    start = chain[0].source if chain else evidence.target
    skipped = migrations.between(args.source or RELEASES[0], start)
    reporter = _Report(args, _notices(inst, evidence, skipped))
    if chain:
        try:
            runner.run(inst, chain, reporter=reporter, evidence=evidence)
        except LockHeldError, JournalCorruptError:
            raise
        except Exception as exc:
            if runner.status(inst).pending:
                raise Failure(Exit.RECOVER, f'Unfinished transaction; run recover: {exc}') from exc
            if reporter.failed:
                raise Failure(
                    Exit.ROLLED_BACK, f'Migration rolled back; earlier commits remain: {exc}'
                ) from exc
            raise
    else:
        if not args.json:
            _print('Nothing to do.')
        reporter.run_finished(0, 0, ())
    status = runner.status(inst)
    backups = str(inst.root / '.upgrade') if status.committed else None
    if args.json:
        print(
            json.dumps(
                {
                    'event': 'summary',
                    'backups': backups,
                    'not_upgraded': evidence.below_floor,
                    'baseline_size': status.baseline_size,
                }
            )
        )
        return
    for home, path in evidence.below_floor:
        _print(f'Not upgraded (below floor): {home}: {path}')
    if backups:
        _print(
            f'Retained baseline: {backups} ({status.baseline_size} bytes); external backups sit beside '
            'their files. rollback restores the baseline; finalize removes backups.'
        )


def _recover(inst: Installation, args: argparse.Namespace) -> runner.RecoveryOutcome | None:
    try:
        result = runner.recover(inst, rollback=getattr(args, 'rollback', False), reporter=NullReporter())
    except LockHeldError, JournalCorruptError:
        raise
    except (OSError, UpgradeError) as exc:
        raise Failure(
            Exit.RECOVER, f'Recovery blocked; resolve the problem and retry recover: {exc}'
        ) from exc
    if result and not args.json:
        report = PlainReporter(sys.stdout)
        report.recovered(result.source, result.target, result.outcome)
        if result.owed is None:
            _print('Older journal: owed work unknown.')
        elif result.owed:
            report.run_finished(1, 1, result.owed)
    if args.json and args.command == 'run' and result:
        print(json.dumps({'event': 'recovered', **asdict(result)}))
    return result


def _maintenance(inst: Installation, args: argparse.Namespace, status: runner.Status) -> None:
    recovered = None
    if status.pending or args.command == 'recover':
        recovered = _recover(inst, args)
        if args.command == 'recover':
            if args.json:
                print(json.dumps(asdict(recovered) if recovered else {'outcome': 'nothing-to-do'}))
            elif not recovered:
                _print('Nothing to recover.')
            return
        inst = discover(inst.root)
        status = runner.status(inst)
    if args.command == 'rollback':
        # Adapter: runner.rollback silently succeeds on an empty/finalized baseline.
        if not status.committed:
            raise Failure(Exit.REFUSED, 'No retained baseline; rollback is unavailable after finalize.')
        if problems := liveness.check(inst):
            raise Failure(Exit.REFUSED, 'Stop Hermes before rollback', *problems)
        try:
            runner.rollback(inst, force=args.force, reporter=NullReporter())
        except ChangedPathError as exc:
            if runner.status(inst).pending:
                raise Failure(Exit.RECOVER, f'Undo interrupted; run recover: {exc}') from exc
            raise Failure(Exit.REFUSED, f'{exc}; --force discards later changes.') from exc
        outcome, message = 'rolled-back', 'Baseline restored.'
    else:
        runner.finalize(inst)
        outcome, message = 'finalized', 'Backups removed; rollback is no longer available.'
    if args.json:
        print(json.dumps({'outcome': outcome, 'recovery': asdict(recovered) if recovered else None}))
    else:
        _print(message)


def _dispatch(args: argparse.Namespace, coverage: CoverageSource) -> None:
    if args.command in ('plan', 'run'):
        try:
            versions.chain_between(RELEASES[0] if args.source is None else args.source, args.target)
        except UpgradeError as exc:
            raise Failure(Exit.USAGE, str(exc)) from exc
    inst = _installation(args.home)
    status = runner.status(inst)
    if args.command not in ('plan', 'run') and not (status.pending or status.committed):
        evidence = detect(inst)
        if evidence.no_evidence and not (evidence.below_floor or evidence.too_new):
            raise Failure(Exit.REFUSED, f'Not a recognized Hermes installation: {inst.root}')
    if args.command == 'status':
        if args.json:
            print(json.dumps(asdict(status)))
        else:
            _print(f'Retained baseline: {status.baseline_size} bytes, {len(status.committed)} migrations')
            for source, target in status.committed:
                _print(f'  {source} → {target}')
            if status.pending:
                _print(f'Unfinished transaction {status.pending}; run recover.')
        return
    if args.command == 'plan' and status.pending:
        raise Failure(Exit.RECOVER, f'Unfinished transaction {status.pending}; run recover before planning.')
    if args.command in ('plan', 'run'):
        if status.pending:
            _recover(inst, args)
            inst = discover(inst.root)
        _upgrade(inst, args, coverage)
    else:
        _maintenance(inst, args, status)


def main(argv: Sequence[str] | None = None, *, coverage: CoverageSource = registry.coverage) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        _dispatch(_parser().parse_args(args), coverage)
        return Exit.OK
    except SystemExit as exc:  # argparse help/version
        return int(exc.code or 0)
    except Exception as exc:
        if '--debug' in args:
            traceback.print_exc()
        if isinstance(exc, Failure):
            failure = exc
        elif isinstance(exc, JournalCorruptError):
            failure = Failure(Exit.JOURNAL, f'Unrecoverable journal: {exc}')
        elif isinstance(exc, LockHeldError):
            failure = Failure(Exit.REFUSED, f'Upgrade lock held: {exc}')
        elif isinstance(exc, (OSError, UpgradeError)):
            failure = Failure(Exit.REFUSED, str(exc))
        else:
            failure = Failure(Exit.INTERNAL, f'{type(exc).__name__}: {exc}')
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
