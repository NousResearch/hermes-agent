"""API admission never blocks the shared owner loop on a held SQLite writer (every HTTP door)."""
import asyncio
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing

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
AUTH = {'Authorization': 'Bearer ' + KEY}

DOORS = [
    ('chat', '/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'hi'}]}, {}, 200),
    ('responses', '/v1/responses', {'input': 'hi'}, {'Idempotency-Key': 'resp-1'}, 200),
    ('runs', '/v1/runs', {'input': 'hi'}, {}, 202),
]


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
    attempts, attempted, ended = [], threading.Event(), threading.Event()

    def trace(sql):  # SQLite calls this as a statement starts, before BEGIN IMMEDIATE waits for the lock
        if sql == 'BEGIN IMMEDIATE' and not attempts:
            attempts.append(time.monotonic())
            attempted.set()

    def release():
        contended = attempted.wait(FALLBACK_S) and not ended.wait(HOLD_S)
        holder.execute('COMMIT')
        return contended, time.monotonic()
    raw_holder(owner.persistence)._execute_write(lambda conn: conn.set_trace_callback(trace))
    location = store_location(owner.persistence.scope)
    async with TestClient(TestServer(app)) as client:
        # Another process holds the profile's state.db writer (a long transaction).
        with (closing(sqlite3.connect(location, timeout=0, isolation_level=None, check_same_thread=False)) as holder,
              ThreadPoolExecutor(1) as pool):
            holder.execute('BEGIN IMMEDIATE')
            request = asyncio.create_task(client.post(path, json=body, headers={**AUTH, **headers}))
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
                await asyncio.gather(asyncio.wait_for(request, FALLBACK_S), return_exceptions=True)
                contended, released = releasing.result()
        response = await request
        assert response.status == expected, await response.text()
    assert contended, 'the admission must wait for the held writer, not answer without it'
    # Other sessions, timers and sockets kept running while the admission waited on the writer.
    # Only that wait counts, not the request's setup before it or the turn after it.
    gaps = [min(now, released) - max(last, attempts[0]) for last, now in ticks
            if last < released and now > attempts[0]]
    assert max(gaps) < HOLD_S / 3, f'owner loop stalled {max(gaps):.2f}s behind the admission write'
