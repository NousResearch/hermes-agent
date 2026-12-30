"""Receipt polling joins the writer's short lock even when replacement rewrites in place."""
import asyncio
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from functools import partial
import json
import os
import threading

import pytest

from bots.live_delivery import _locked, _write, await_delivery, await_delivery_async, read_delivery_result


@pytest.mark.parametrize('read', [
    pytest.param(read_delivery_result, id='inspect'),
    pytest.param(partial(await_delivery, timeout=5), id='wait'),
])
def test_reader_never_observes_a_contended_partial_rewrite(tmp_path, read):
    key = 'a' * 32
    record = dict(delivery_id=key, admission_id='owned', status='queued', reply='')
    with _locked(tmp_path) as root:
        _write(root / f'{key}.json', record)
    writing, finish = threading.Event(), threading.Event()
    completed = dict(record, status='settled', reply='complete owner reply')
    encoded = json.dumps(completed)
    def rewrite():
        with _locked(tmp_path) as root, (root / f'{key}.json').open('w', encoding='utf-8') as stream:
            middle = len(encoded) // 2
            stream.write(encoded[:middle])
            stream.flush()
            writing.set()
            assert finish.wait(10)
            stream.write(encoded[middle:])
    with ThreadPoolExecutor(2) as pool:
        writer = pool.submit(rewrite)
        assert writing.wait(5)
        reader = pool.submit(read, tmp_path, key)
        try:
            with pytest.raises(TimeoutError):
                reader.result(timeout=2)
        finally:
            finish.set()
            writer.result(timeout=5)
        assert reader.result(timeout=5) == completed


@pytest.mark.asyncio
async def test_async_wait_lets_another_coroutine_publish_the_complete_reply(tmp_path):
    key = 'b' * 32
    pending = dict(delivery_id=key, status='canonical', author={'id': 'bot:reader'})
    complete = dict(pending, status='settled', reply='complete owner reply')
    with _locked(tmp_path) as root:
        _write(root / f'{key}.json', pending)

    observed = asyncio.Event()

    def keep_waiting():
        observed.set()
        return False

    async def publish():
        await asyncio.wait_for(observed.wait(), timeout=5)
        with _locked(tmp_path, timeout=0) as root:
            _write(root / f'{key}.json', complete)

    reply, _ = await asyncio.gather(
        await_delivery_async(tmp_path, key, timeout=5, should_stop=keep_waiting), publish(),
    )
    assert reply == complete


def test_wait_can_expire_while_the_publisher_holds_the_lock(tmp_path):
    key = 'a' * 32
    with ThreadPoolExecutor(1) as pool:
        with _locked(tmp_path) as root:
            _write(root / f'{key}.json', dict(delivery_id=key, status='queued'))
            waiter = pool.submit(await_delivery, tmp_path, key, timeout=0)
            assert waiter.result(timeout=3) is None


@pytest.mark.platforms('posix')
def test_wait_does_not_treat_an_inaccessible_mailbox_as_missing(tmp_path):
    runtime = tmp_path / 'runtime'
    runtime.mkdir(mode=0)
    try:
        if os.access(runtime, os.X_OK):
            pytest.skip('process can traverse mode 000 directories')
        with pytest.raises(PermissionError):
            await_delivery(tmp_path, 'a' * 32, timeout=0)
    finally:
        runtime.chmod(0o700)
