"""Flush progress as it happens, either for a person or a JSON-lines consumer."""

import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from typing import Literal, TextIO

from hermes_upgrade.engine.api import Owed, Reporter

type _Outcome = Literal['rolled-back', 'completed']


class PlainReporter:
    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        self._status = ''
        self._last_percent = -10

    def _write(self, text: str) -> None:
        encoding = self._stream.encoding
        if encoding:
            try:
                text.encode(encoding)
            except UnicodeEncodeError:
                text = text.replace('→', '->').encode('ascii', 'backslashreplace').decode('ascii')
        self._stream.write(text)
        self._stream.flush()

    def _line(self, text: str) -> None:
        self._write(_single_line(text) + '\n')

    def run_started(self, total_migrations: int, source: str, target: str) -> None:
        self._line(f'run: {source} → {target} ({total_migrations} migrations)')

    def migration_started(self, index: int, total: int, source: str, target: str, step_units: int) -> None:
        self._line(f'[migration {index}/{total}] {source} → {target}  '
                   f'({index - 1} done, {total - index} left after this one)')
        if step_units == 0:
            self._line('  0 steps, no data changes')

    def step_started(self, index: int, total: int, title: str, home: str) -> None:
        suffix = '' if home == 'root' else f' (profile: {home.removeprefix("profile:")})'
        self._status = _single_line(f'  [step {index}/{total}] {title}{suffix}')
        self._last_percent = -10
        self._line(self._status)

    def step_progress(self, done: int, total: int) -> None:
        percent = _percent(done, total)
        if percent >= self._last_percent + 10:
            self._line(f'{self._status}  {percent}%')
            self._last_percent = percent

    def step_finished(self, index: int, total: int, *, skipped: bool) -> None:
        self._line(f'  [step {index}/{total}] ' + ('skipped (nothing to do)' if skipped else 'done'))

    def committing(self, operations: int) -> None:
        self._line(f'  committing {operations} paths')

    def migration_committed(self, index: int, total: int) -> None:
        self._line(f'[migration {index}/{total}] done')

    def migration_failed(self, index: int, total: int, error: str) -> None:
        self._line(f'[migration {index}/{total}] FAILED: {error}')

    def recovered(self, source: str, target: str, outcome: _Outcome) -> None:
        self._line(f'recovered {source} → {target}: {outcome}')

    def run_finished(self, completed: int, total: int, owed: Sequence[Owed]) -> None:
        self._line(f'completed {completed}/{total} migrations')
        groups: defaultdict[str, list[Owed]] = defaultdict(list)
        for item in owed:
            groups[item.migration].append(item)
        for migration, items in groups.items():
            self._line(f'  owed {migration}:')
            for item in items:
                self._line(f'    {item.home}: {item.kind}: {item.message}')


def _single_line(text: str) -> str:
    return text.replace('\r', r'\r').replace('\n', r'\n')


def _percent(done: int, total: int) -> int:
    return min(100, max(0, done * 100 // total)) if total > 0 else 0


class TtyReporter(PlainReporter):
    def __init__(self, stream: TextIO) -> None:
        super().__init__(stream)
        self._width = 0

    def step_progress(self, done: int, total: int) -> None:
        status = f'{self._status}  {_percent(done, total)}%'
        self._write('\r' + status.ljust(self._width))
        self._width = len(status)

    def _line(self, text: str) -> None:
        if self._width:
            self._write('\n')
            self._width = 0
        super()._line(text)


class JsonReporter:
    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        self._steps_done = self._steps_left = 0

    def _emit(self, event: str, **fields: object) -> None:
        self._stream.write(json.dumps({'event': event, **fields}, ensure_ascii=True) + '\n')
        self._stream.flush()

    def run_started(self, total_migrations: int, source: str, target: str) -> None:
        self._emit('run_started', total_migrations=total_migrations, source=source, target=target)

    def migration_started(self, index: int, total: int, source: str, target: str, step_units: int) -> None:
        self._emit('migration_started', index=index, total=total, source=source, target=target,
                   step_units=step_units, migrations_done=index - 1, migrations_left=total - index)

    def step_started(self, index: int, total: int, title: str, home: str) -> None:
        self._steps_done, self._steps_left = index - 1, total - index
        self._emit('step_started', index=index, total=total, title=title, home=home,
                   steps_done=self._steps_done, steps_left=self._steps_left)

    def step_progress(self, done: int, total: int) -> None:
        self._emit('step_progress', done=done, total=total,
                   steps_done=self._steps_done, steps_left=self._steps_left)

    def step_finished(self, index: int, total: int, *, skipped: bool) -> None:
        self._emit('step_finished', index=index, total=total, skipped=skipped,
                   steps_done=index - 1, steps_left=total - index)

    def committing(self, operations: int) -> None:
        self._emit('committing', operations=operations)

    def migration_committed(self, index: int, total: int) -> None:
        self._emit('migration_committed', index=index, total=total)

    def migration_failed(self, index: int, total: int, error: str) -> None:
        self._emit('migration_failed', index=index, total=total, error=error)

    def recovered(self, source: str, target: str, outcome: _Outcome) -> None:
        self._emit('recovered', source=source, target=target, outcome=outcome)

    def run_finished(self, completed: int, total: int, owed: Sequence[Owed]) -> None:
        self._emit('run_finished', completed=completed, total=total, owed=[asdict(item) for item in owed])


class NullReporter:
    def run_started(self, total_migrations: int, source: str, target: str) -> None: pass
    def migration_started(self, index: int, total: int, source: str, target: str, step_units: int) -> None:
        pass

    def step_started(self, index: int, total: int, title: str, home: str) -> None: pass
    def step_progress(self, done: int, total: int) -> None: pass
    def step_finished(self, index: int, total: int, *, skipped: bool) -> None: pass
    def committing(self, operations: int) -> None: pass
    def migration_committed(self, index: int, total: int) -> None: pass
    def migration_failed(self, index: int, total: int, error: str) -> None: pass
    def recovered(self, source: str, target: str, outcome: _Outcome) -> None: pass
    def run_finished(self, completed: int, total: int, owed: Sequence[Owed]) -> None: pass


def make_reporter(stream: TextIO, *, json: bool) -> Reporter:
    if json:
        return JsonReporter(stream)
    return TtyReporter(stream) if stream.isatty() else PlainReporter(stream)
