"""Exercise the complete stream, including recovery before a run and failure during it."""

import io
import json
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict

from hermes_upgrade.engine.api import Owed, Reporter
from hermes_upgrade.engine.progress import (
    JsonReporter,
    NullReporter,
    PlainReporter,
    TtyReporter,
    make_reporter,
)

OWED = [Owed('A__B', 'root', 'sync', 'fetch'), Owed('A__B', 'profile:work', 'sync', 'fetch again')]


def run(r: Reporter) -> None:
    r.recovered('A', 'B', 'rolled-back')
    r.run_started(3, 'A', 'D')
    r.migration_started(1, 3, 'A', 'B', 2)
    r.step_started(1, 2, 'schema → 2', 'profile:work')
    for done in (10, 11, 25):
        r.step_progress(done, 100)
    r.step_finished(1, 2, skipped=False)
    r.step_started(2, 2, 'index', 'root')
    r.step_finished(2, 2, skipped=True)
    r.committing(4)
    r.migration_committed(1, 3)
    r.migration_started(2, 3, 'B', 'C', 0)
    r.migration_committed(2, 3)
    r.migration_started(3, 3, 'C', 'D', 1)
    r.step_started(1, 1, 'last', 'root')
    r.migration_failed(3, 3, 'disk full')
    r.run_finished(2, 3, OWED)


PLAIN = '''recovered A → B: rolled-back
run: A → D (3 migrations)
[migration 1/3] A → B  (0 done, 2 left after this one)
  [step 1/2] schema → 2 (profile: work)
  [step 1/2] schema → 2 (profile: work)  10%
  [step 1/2] schema → 2 (profile: work)  25%
  [step 1/2] done
  [step 2/2] index
  [step 2/2] skipped (nothing to do)
  committing 4 paths
[migration 1/3] done
[migration 2/3] B → C  (1 done, 1 left after this one)
  0 steps, no data changes
[migration 2/3] done
[migration 3/3] C → D  (2 done, 0 left after this one)
  [step 1/1] last
[migration 3/3] FAILED: disk full
completed 2/3 migrations
  owed A__B:
    root: sync: fetch
    profile:work: sync: fetch again
'''


class CheckedStream(io.StringIO):
    """Detect any output that remains buffered when a second write or a read occurs."""

    dirty: bool = False

    def write(self, text: str) -> int:
        assert not self.dirty
        self.dirty = True
        return super().write(text)

    def flush(self) -> None:
        self.dirty = False
        super().flush()

    def getvalue(self) -> str:
        assert not self.dirty
        return super().getvalue()


class Tty(CheckedStream):
    def isatty(self) -> bool:
        return True


def test_text() -> None:
    for stream, cls in [(CheckedStream(), PlainReporter), (Tty(), TtyReporter)]:
        reporter = make_reporter(stream, json=False)
        assert type(reporter) is cls
        run(reporter)
        status = '  [step 1/2] schema → 2 (profile: work)  '
        tty = PLAIN.replace(status + '10%\n' + status + '25%',
                            '\r' + status + '10%\r' + status + '11%\r' + status + '25%')
        assert stream.getvalue() == (tty if cls is TtyReporter else PLAIN)


def test_ascii() -> None:
    # The reporter writes one logical LF; the caller owns text-stream translation.
    for newline in ('', '\r\n'):
        raw = io.BytesIO()
        with io.TextIOWrapper(raw, encoding='ascii', newline=newline) as stream:
            run(PlainReporter(stream))
            expected = PLAIN.replace('→', '->').replace('\n', newline or '\n')
            assert raw.getvalue() == expected.encode('ascii')
            PlainReporter(stream).migration_failed(1, 1, 'é')


def test_json_and_null() -> None:
    capture = io.StringIO()
    with redirect_stderr(capture), redirect_stdout(capture):
        run(NullReporter())
    assert capture.getvalue() == ''
    stream = Tty()
    reporter = make_reporter(stream, json=True)
    assert isinstance(reporter, JsonReporter)
    run(reporter)
    def migration(i: int, src: str, dst: str, units: int) -> dict[str, object]:
        return dict(event='migration_started', index=i, total=3, source=src, target=dst,
                    step_units=units, migrations_done=i-1, migrations_left=3-i)
    def step(event: str, i: int, total: int, **fields: object) -> dict[str, object]:
        return dict(event=event, index=i, total=total, steps_done=i-1, steps_left=total-i, **fields)
    assert [json.loads(line) for line in stream.getvalue().splitlines()] == [
        dict(event='recovered', source='A', target='B', outcome='rolled-back'),
        dict(event='run_started', total_migrations=3, source='A', target='D'),
        migration(1, 'A', 'B', 2),
        step('step_started', 1, 2, title='schema → 2', home='profile:work'),
        *(dict(event='step_progress', done=d, total=100, steps_done=0, steps_left=1) for d in (10, 11, 25)),
        step('step_finished', 1, 2, skipped=False), step('step_started', 2, 2, title='index', home='root'),
        step('step_finished', 2, 2, skipped=True), dict(event='committing', operations=4),
        dict(event='migration_committed', index=1, total=3), migration(2, 'B', 'C', 0),
        dict(event='migration_committed', index=2, total=3), migration(3, 'C', 'D', 1),
        step('step_started', 1, 1, title='last', home='root'),
        dict(event='migration_failed', index=3, total=3, error='disk full'),
        dict(event='run_finished', completed=2, total=3, owed=[asdict(item) for item in OWED]),
    ]
