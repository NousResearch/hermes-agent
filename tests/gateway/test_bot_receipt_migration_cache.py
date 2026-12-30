"""Migration scan skips unchanged terminal receipts on steady-state Bot Chat deliveries (#177650).

``_deliver`` runs ``_migrate`` under ``mailbox_lock`` on every new delivery to catch legacy
unmigrated tickets and stale pre-admission pins. Re-reading and JSON-parsing every historical
settled/failed/cancelled receipt on every delivery made delivery latency O(lifetime deliveries).
The per-authority ``(mtime_ns, ctime_ns, size, ino)`` cache skips unchanged terminal
canonical/refused receipts in ``_migrate`` while keeping full scans on startup
``recover_bot_deliveries`` and still reading any newly added, modified, legacy, pin, or malformed
receipt.
"""
from __future__ import annotations

import asyncio
from types import MappingProxyType
import uuid

import pytest

from bots.live_delivery import _locked, _read as real_read, _write, read_delivery_result
from gateway import session_bot

pytest_plugins = ['tests.gateway.test_session_bot_retry']


def _write_terminal_receipt(home, key: str, *, status: str = 'settled', refused: bool = False):
    record = {
        'delivery_id': key,
        'status': status,
        'profile_home': str(home.resolve()),
        'session_id': 'sess-1',
        'principal_id': 'bot-a',
        'message': 'historical payload ' * 10,
        'reply': 'settled reply ' * 10,
        'error': '',
        'reason': '',
    }
    if refused:
        record['refused'] = True
    else:
        record['admission_id'] = f'adm-{key[:8]}'
    with _locked(home) as root:
        _write(root / f'{key}.json', record)
        return root / f'{key}.json'


def _write_legacy_ticket(home, chat_id: str, key: str, *, sequence: int = 1, message: str = 'legacy'):
    with _locked(home) as root:
        _write(root / f'{key}.json', {
            'id': key,
            'delivery_id': key,
            'status': 'queued',
            'created_at': sequence,
            'sequence': sequence,
            'message': message,
            'owner': {
                'profile_home': str(home.resolve()),
                'session_id': chat_id,
                'lease_id': 'departed',
                'live_session_id': 'old-native',
            },
        })
        return root / f'{key}.json'


@pytest.mark.asyncio
async def test_deliver_migration_skips_unchanged_terminal_receipts(bot, monkeypatch):
    """After one pass caches historical terminal receipts, subsequent deliveries perform zero
    JSON reads on them while still detecting newly written legacy tickets, same-name replacements,
    and deleted files."""
    bot.authority._schedule = lambda ref: None
    keys = [uuid.uuid4().hex for _ in range(40)]
    for idx, key in enumerate(keys):
        if idx % 4 == 0:
            _write_terminal_receipt(bot.home, key, status='failed', refused=True)
        else:
            status = ('settled', 'failed', 'cancelled')[idx % 3]
            _write_terminal_receipt(bot.home, key, status=status)

    reads: list[str] = []

    def counting_read(path):
        reads.append(path.name)
        return real_read(path)

    monkeypatch.setattr(session_bot, '_read', counting_read)

    # First delivery warms the per-authority terminal receipt cache.
    d1 = uuid.uuid4().hex
    await session_bot.deliver(bot.connection, dict(id=d1, profile='default', message='first'))
    assert len(reads) >= len(keys)

    # Second delivery: all 40 unchanged terminal receipts must be skipped without _read(),
    # and the cached snapshot passed to scan_receipts is the stored read-only MappingProxyType
    # directly (no per-delivery O(history) dict copy on the event loop).
    snapshot_before = session_bot._migration_terminal_cache(bot.authority, bot.home)
    assert isinstance(snapshot_before, MappingProxyType)
    assert session_bot._migration_terminal_cache(bot.authority, bot.home) is snapshot_before
    with pytest.raises(TypeError):
        snapshot_before['mutated.json'] = (0, 0, 0, 0)  # type: ignore[index]

    seen_skip_snapshots: list[object] = []
    real_scan_receipts = session_bot.scan_receipts

    async def spy_scan_receipts(*args, **kwargs):
        seen_skip_snapshots.append(kwargs.get('skip_terminal'))
        return await real_scan_receipts(*args, **kwargs)

    monkeypatch.setattr(session_bot, 'scan_receipts', spy_scan_receipts)
    reads.clear()
    d2 = uuid.uuid4().hex
    await session_bot.deliver(bot.connection, dict(id=d2, profile='default', message='second'))
    assert seen_skip_snapshots == [snapshot_before]
    assert not any(f'{k}.json' in reads for k in keys), f'terminal receipts re-read: {reads}'

    # Exact-ID lookups still see the retained historical receipts on disk.
    stored = read_delivery_result(bot.home, keys[1])
    assert stored is not None and stored['delivery_id'] == keys[1]

    # Replacing a cached terminal receipt under the EXACT SAME filename with a queued legacy
    # ticket must invalidate that entry and admit the legacy ticket before the new delivery.
    replaced_key = keys[0]
    _write_legacy_ticket(bot.home, bot.chat, replaced_key, sequence=1, message='replaced same-name legacy')
    reads.clear()
    d3 = uuid.uuid4().hex
    await session_bot.deliver(bot.connection, dict(id=d3, profile='default', message='third'))
    assert f'{replaced_key}.json' in reads
    assert not any(f'{k}.json' in reads for k in keys[1:])
    rows = [r.request_id for r in bot.authority.persistence.admissions.list(session_id=bot.chat, pending_only=False)]
    assert 'bot:' + replaced_key in rows
    assert rows.index('bot:' + replaced_key) < rows.index('bot:' + d3)

    # Dropping a brand-new legacy ticket into the directory is also detected and migrated.
    legacy_key = uuid.uuid4().hex
    _write_legacy_ticket(bot.home, bot.chat, legacy_key, sequence=2, message='late legacy ticket')
    reads.clear()
    d4 = uuid.uuid4().hex
    await session_bot.deliver(bot.connection, dict(id=d4, profile='default', message='fourth'))
    assert f'{legacy_key}.json' in reads
    assert not any(f'{k}.json' in reads for k in keys[1:])
    rows = [r.request_id for r in bot.authority.persistence.admissions.list(session_id=bot.chat, pending_only=False)]
    assert 'bot:' + legacy_key in rows

    # Deleting cached terminal files prunes them from the per-home cache on the next pass.
    removed = keys[1:6]
    with _locked(bot.home) as root:
        for k in removed:
            (root / f'{k}.json').unlink()
    d5 = uuid.uuid4().hex
    await session_bot.deliver(bot.connection, dict(id=d5, profile='default', message='fifth'))
    cached = session_bot._migration_terminal_cache(bot.authority, bot.home)
    for k in removed:
        assert f'{k}.json' not in cached
    for k in keys[6:]:
        assert f'{k}.json' in cached


@pytest.mark.asyncio
async def test_concurrent_deliveries_and_multi_home_cache_isolation(bot, tmp_path, monkeypatch):
    """Concurrent deliveries keep warm reads at zero; separate profile homes stay isolated."""
    bot.authority._schedule = lambda ref: None
    keys = [uuid.uuid4().hex for _ in range(20)]
    for key in keys:
        _write_terminal_receipt(bot.home, key, status='settled')

    # Warm cache for bot.home.
    await session_bot.deliver(bot.connection, dict(id=uuid.uuid4().hex, profile='default', message='warm'))

    reads: list[str] = []

    def counting_read(path):
        reads.append(path.name)
        return real_read(path)

    monkeypatch.setattr(session_bot, '_read', counting_read)

    # Fire 6 concurrent deliveries against the same authority.
    batch = [uuid.uuid4().hex for _ in range(6)]
    await asyncio.gather(*(
        session_bot.deliver(bot.connection, dict(id=did, profile='default', message=f'msg-{i}'))
        for i, did in enumerate(batch)
    ))
    assert not any(f'{k}.json' in reads for k in keys), f'concurrent warm reads hit cache: {reads}'

    # Seed an unrelated profile home in the same authority's cache table and confirm deliveries
    # on bot.home never overwrite or evict the other home's entries.
    other_home = tmp_path / 'other-profile'
    other_home.mkdir()
    other_sentinel = {'other.json': (1, 1, 10, 99)}
    session_bot._store_migration_terminal_cache(bot.authority, other_home, other_sentinel)
    await session_bot.deliver(bot.connection, dict(id=uuid.uuid4().hex, profile='default', message='after-seed'))
    assert session_bot._migration_terminal_cache(bot.authority, other_home) == other_sentinel


@pytest.mark.asyncio
async def test_startup_recovery_reads_all_and_warms_migration_cache(bot, monkeypatch):
    """Startup ``recover_bot_deliveries`` always performs a full scan (so failed admission-backed
    receipts still reach ``_result`` and ``_maybe_retry``) and seeds the migration cache so even
    the very first ``deliver`` after restart skips unchanged terminal receipts."""
    bot.authority._schedule = lambda ref: None
    keys = [uuid.uuid4().hex for _ in range(10)]
    for key in keys:
        _write_terminal_receipt(bot.home, key, status='settled')

    reads: list[str] = []

    def counting_read(path):
        reads.append(path.name)
        return real_read(path)

    monkeypatch.setattr(session_bot, '_read', counting_read)

    # Fresh startup recovery reads every terminal receipt and warms the cache.
    await session_bot.recover_bot_deliveries(bot.authority)
    for key in keys:
        assert f'{key}.json' in reads

    # The very first delivery after startup recovery skips all 10 unchanged terminal receipts.
    reads.clear()
    await session_bot.deliver(bot.connection, dict(id=uuid.uuid4().hex, profile='default', message='first-after-boot'))
    assert not any(f'{k}.json' in reads for k in keys), f'first delivery after recovery re-read: {reads}'

    # A subsequent recovery pass still bypasses the warm skip cache and reads every receipt fresh.
    reads.clear()
    await session_bot.recover_bot_deliveries(bot.authority)
    for key in keys:
        assert f'{key}.json' in reads
