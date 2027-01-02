"""``_fit_archive`` must keep every live row and the newest archived rows that fit, and stop
serializing discarded rows once over ``RESUME_HISTORY_BYTES`` (the result is unchanged: the
``truncated`` flag already records the cut)."""
import json

from gateway.session_local_recovery import RESUME_HISTORY_BYTES, _fit_archive


def _row(row_id, size=100):
    return {'_row_id': row_id, 'content': 'x' * size}


def test_live_rows_always_kept_even_over_budget():
    live = [_row(3, RESUME_HISTORY_BYTES)]  # live alone blows the budget
    display = [_row(1), _row(2), _row(3, RESUME_HISTORY_BYTES)]
    kept, truncated = _fit_archive(live, display)
    assert [r['_row_id'] for r in kept] == [3]
    assert truncated is True


def test_over_budget_archived_rows_are_not_serialized():
    # Row 1 is huge; after the budget blows on row 2 the fit must not serialize row 1 at all.
    live = [_row(4)]
    # Explodes if anything sizes it: a discarded row must never reach json.dumps.
    class _Exploding(str):
        def __len__(self):
            raise AssertionError('serialized a discarded row')
    huge = {'_row_id': 1, 'content': _Exploding('x' * 10)}
    display = [huge, _row(2, RESUME_HISTORY_BYTES), _row(3), _row(4)]
    kept, truncated = _fit_archive(live, display)
    assert [r['_row_id'] for r in kept] == [3, 4]
    assert truncated is True


def test_result_identical_to_naive_fit():
    sizes = {1: 100, 2: 200, 3: 300, 4: 400, 5: 500}
    live = [_row(5, sizes[5]), _row(4, sizes[4])]
    display = [_row(i, sizes[i]) for i in (1, 2, 3, 4, 5)]
    kept, truncated = _fit_archive(live, display)
    # naive oracle
    live_ids = {r['_row_id'] for r in live}
    used = sum(len(json.dumps(r, default=str)) for r in live)
    want, want_trunc = [], False
    for r in reversed(display):
        if r['_row_id'] not in live_ids:
            used += len(json.dumps(r, default=str))
            want_trunc = want_trunc or used > RESUME_HISTORY_BYTES
            if want_trunc:
                continue
        want.append(r)
    assert kept == want[::-1]
    assert truncated == want_trunc


def test_everything_fits_no_truncation():
    live = [_row(2)]
    display = [_row(1), _row(2)]
    kept, truncated = _fit_archive(live, display)
    assert [r['_row_id'] for r in kept] == [1, 2]
    assert truncated is False
