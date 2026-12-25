"""Resume should size only rows that can affect the archive cutoff."""
import json
from types import SimpleNamespace

from gateway import session_local_recovery as recovery


def test_resume_does_not_encode_discarded_prefix(monkeypatch):
    seen = []

    def encode(row, **kwargs):
        seen.append(row['_row_id'])
        return json.dumps(row, **kwargs)

    monkeypatch.setattr(recovery, 'json', SimpleNamespace(dumps=encode))
    rows = [{'_row_id': i, 'content': '한글'} for i in range(5)]
    live = [rows[1], rows[4]]
    monkeypatch.setattr(recovery, 'RESUME_HISTORY_BYTES', 3 * len(json.dumps(rows[0])))
    assert recovery._fit_archive(live, rows) == ([rows[1], rows[3], rows[4]], True)
    assert 0 not in seen


def test_live_rows_survive_an_exhausted_budget(monkeypatch):
    monkeypatch.setattr(recovery, 'RESUME_HISTORY_BYTES', 1)
    live = [{'_row_id': 1}, {'_row_id': 3}]
    assert recovery._fit_archive(live, [live[0], {'_row_id': 2}, live[1]]) == (live, True)
    assert recovery._fit_archive(live, live) == (live, False)


def test_live_only_needs_no_sizing(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError('sized a live-only transcript')

    monkeypatch.setattr(recovery, 'json', SimpleNamespace(dumps=unexpected))
    live = [{'_row_id': 1, 'content': 'hello'}]
    assert recovery._fit_archive(live, live) == (live, False)
