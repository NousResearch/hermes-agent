"""API admission never blocks the shared owner loop on a held SQLite writer (every HTTP door)."""
import asyncio
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing, contextmanager

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

# The runner's module is loaded before any adapter serves in production. Left to the drain check, its first import
# (0.3 s, about 1 s without bytecode) runs on the loop inside the first request and reads as a writer stall.
import gateway.run
from persistence_assembly import store_location
from tests.fixtures.storage_holder import raw_holder

KEY = 'off-loop-admission-key-long-enough'
HOLD_S = 1.5  # from the request's first write attempt
FALLBACK_S = 30  # releases a writer no request ever asked for, which fails the test
REQUEST_S = 60  # a hung request fails the test
AUTH = {'Authorization': 'Bearer ' + KEY}

DOORS = [
    ('chat', '/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'hi'}]}, {}, 200),
    ('responses', '/v1/responses', {'input': 'hi'}, {'Idempotency-Key': 'resp-1'}, 200),
    ('runs', '/v1/runs', {'input': 'hi'}, {}, 202),
]


@contextmanager
def traced_writer(store, trace):
    holder = raw_holder(store)
    holder._execute_write(lambda conn: conn.set_trace_callback(trace))
    try:
        yield
    finally:
        holder._execute_write(lambda conn: conn.set_trace_callback(None))


@pytest.mark.asyncio
@pytest.mark.parametrize('name,path,body,headers,expected', DOORS, ids=[d[0] for d in DOORS])
async def test_admission_waits_for_the_writer_off_the_owner_loop(api, owner, monkeypatch, name, path, body,
                                                                headers, expected):
    from gateway.platforms import api_server_runs

    async def handle(event):
        from gateway.session_results import execution_result
        execution_result.get()['result'] = {'final_response': 'ok', 'messages': []}
        return 'ok'

    async def no_execution(*args, **kwargs):
        pass
    owner.runner._handle_message = handle
    monkeypatch.setattr(api_server_runs, '_execute_run', no_execution)
    api._api_key = KEY
    app = web.Application()
    app.router.add_post(path, getattr(api, {'chat': '_handle_chat_completions', 'responses': '_handle_responses',
                                            'runs': '_handle_runs'}[name]))
    writes, attempted, admitted, ended = [], threading.Event(), threading.Event(), threading.Event()

    def trace(sql):  # SQLite calls this as a statement starts, before BEGIN IMMEDIATE waits for the lock
        if admitted.is_set():
            return  # the turn's own writes
        if sql == 'BEGIN IMMEDIATE':
            writes.append((time.monotonic(), threading.get_ident()))
            attempted.set()
        elif sql.startswith('INSERT INTO session_admissions('):
            admitted.set()

    def release():
        contended = attempted.wait(FALLBACK_S) and not ended.wait(HOLD_S)
        holder.execute('COMMIT')
        return contended, time.monotonic()
    location = store_location(owner.persistence.scope)
    async with TestClient(TestServer(app)) as client:
        # Another process holds the profile's state.db writer (a long transaction).
        with (traced_writer(owner.persistence, trace),
              closing(sqlite3.connect(location, timeout=0, isolation_level=None, check_same_thread=False)) as holder,
              ThreadPoolExecutor(1) as pool):
            holder.execute('BEGIN IMMEDIATE')
            request = asyncio.create_task(asyncio.wait_for(
                client.post(path, json=body, headers={**AUTH, **headers}), REQUEST_S))
            releasing = pool.submit(release)
            ticks, last = [], time.monotonic()
            try:
                while not request.done():
                    await asyncio.sleep(0.02)
                    now = time.monotonic()
                    ticks.append((last, now))
                    last = now
            finally:
                ended.set()
                attempted.set()
                wait([releasing])
                holder.close()  # frees the writer even if the COMMIT failed, so the request can settle
                await asyncio.wait([request])
                contended, released = releasing.result()
        response = await request
        assert response.status == expected, await response.text()
    assert contended, 'the admission must wait for the held writer, not answer without it'
    # Other sessions, timers and sockets kept running while the admission waited on the writer.
    # Only that wait counts, not the request's setup before it or the turn after it.
    attempt = writes[0][0]
    gaps = [min(now, released) - max(last, attempt) for last, now in ticks if last < released and now > attempt]
    assert max(gaps) < HOLD_S / 3, f'owner loop stalled {max(gaps):.2f}s behind the admission write'
    # The hold meets only the first write (the session binding). The later ones, up to the one that stores the
    # input, must be off the loop as well.
    assert admitted.is_set(), 'no write stored the input'
    assert threading.get_ident() not in {thread for _, thread in writes}, 'an admission write ran on the owner loop'
