"""A Bot DM reply that settled after its sender's waiter exited reaches the sender once (#125337).

The sender's bounded runner can exit while the target still works; the reply then settles into a
receipt nobody polls again. The gateway owns the recovery: the settle hook (``_record_reply``,
``refresh_receipt``), the startup recovery and the housekeeping sweep admit the answer into the
sender's own Bot Chat under the delivery's late identity ``bot:<id>:late``, exactly once, and
stamp the receipt (``late_reply_at``) so no path repeats it. A reply that settles within the
sender's budget, a receipt with no budget (an older build, a no-cap sender), a peer-qualified
author and an author this install does not serve are never delivered late.
"""
import asyncio
import time

import pytest

from bots import live_delivery as live
from gateway.session_bot_late_reply import (_author_local_profile, _late_reply_text, deliver_late_reply_if_due,
                                            late_reply_due, late_reply_identity, sweep_late_replies)

pytest_plugins = ['tests.gateway.test_session_bot_retry']

KEY = 'f' * 32
AUTHOR = {"id": "bot:default", "name": "default", "is_bot": True}


def test_late_reply_due_predicate():
    """Only a settled receipt with a reply that nothing delivered yet, and a sender provably gone
    (stamped) or its budget lapsed past the grace, owes a late delivery."""
    base = dict(status='settled', reply='x', delivery_id='9' * 32)
    now = time.time()
    assert late_reply_due({**base, 'waiter_gone_at': now - 1})
    assert not late_reply_due({**base, 'reply_deadline': now + 3600})
    assert late_reply_due({**base, 'reply_deadline': now - 120}, now=now)
    assert not late_reply_due({**base, 'reply_deadline': now - 30}, now=now)  # grace not lapsed
    assert not late_reply_due({**base, 'reply_deadline': now}, now=now)
    assert late_reply_due({**base, 'reply_deadline': now - 120, 'late_reply_at': now}, now=now) is False
    assert not late_reply_due({**base, 'status': 'failed', 'reply': 'x', 'waiter_gone_at': now})
    assert not late_reply_due({**base, 'reply': '  ', 'waiter_gone_at': now})
    assert not late_reply_due(base)  # no stamp, no deadline: an older build's receipt
    assert not late_reply_due({**base, 'reply_deadline': True})


def test_author_resolution_is_local_bot_ids_only():
    def author(ident, is_bot=True):
        return {"id": ident, "name": ident, "is_bot": is_bot}

    assert _author_local_profile({"author": author("bot:alpha")}) == "alpha"
    assert _author_local_profile({"author": author("bot:conn/alpha")}) is None  # another machine
    assert _author_local_profile({"author": author("bot:alpha", is_bot=False)}) is None
    assert _author_local_profile({"author": author("telegram:42")}) is None
    assert _author_local_profile({"author": "bot:alpha"}) is None
    assert _author_local_profile({}) is None


def test_late_reply_text_is_attributed_and_capped(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    record = dict(profile_home=str(tmp_path), delivery_id='9' * 32, reply='y' * 20000)
    text = _late_reply_text(record)
    assert text.startswith('Reply from @hermes to your request ' + '9' * 32)
    assert '[truncated' in text and len(text) < 16200 and 'Do not resend' in text
    short = _late_reply_text({**record, 'reply': 'the answer'})
    assert 'the answer' in short and 'truncated' not in short


async def _receipt(bot, key):
    return await asyncio.to_thread(live.read_delivery_result, bot.home, key)


async def _settled_receipt(bot, key):
    from tests.waiting import async_wait_until

    async def settled():
        record = await _receipt(bot, key)
        return record is not None and record["status"] == "settled"

    await async_wait_until(settled, timeout=10, what=f'delivery {key[:8]} to settle')
    return await _receipt(bot, key)


def _admission_rows(bot, session_id=None):
    from gateway.session_authority import admission_row

    rows = bot.authority.persistence.admissions.list(session_id=session_id or bot.chat, pending_only=False)
    return [admission_row(r) for r in rows]


@pytest.mark.asyncio
async def test_a_reply_that_settles_after_the_sender_wait_is_delivered_late_once(bot):
    """The sender's budget already lapsed when the admission was made: the settle hook admits the
    answer into the sender's Bot Chat, stamps the receipt, and neither a refresh nor a sweep
    repeats it."""
    from gateway.session_bot import deliver, refresh_receipt
    from tests.waiting import async_wait_until

    receipt = await deliver(bot.connection, dict(id=KEY, profile='default', message='ping',
                                                 author=AUTHOR, reply_deadline=time.time() - 100))
    assert receipt['status'] in {'settled', 'queued', 'claimed'}, receipt

    async def delivered():
        rows = [r for r in _admission_rows(bot) if r['request_id'] == late_reply_identity(KEY)]
        return bool(rows) and rows[0]['status'] == 'terminal'

    await async_wait_until(delivered, timeout=10, what='the late reply to settle')
    record = await _receipt(bot, KEY)
    assert record is not None and record.get('late_reply_at')
    late = [r for r in _admission_rows(bot) if r['request_id'] == late_reply_identity(KEY)]
    assert len(late) == 1, late
    text = late[0]['payload']['text']
    assert 'pong' in text and 'Reply from @' in text and 'Do not resend' in text, text
    await refresh_receipt(bot.authority, bot.home, KEY)
    assert await sweep_late_replies(bot.authority) == 0
    assert len([r for r in _admission_rows(bot) if r['request_id'] == late_reply_identity(KEY)]) == 1


@pytest.mark.asyncio
async def test_a_reply_that_settles_within_the_sender_wait_is_never_delivered_late(bot):
    from gateway.session_bot import deliver

    other = 'a' * 32
    await deliver(bot.connection, dict(id=other, profile='default', message='ping', author=AUTHOR,
                                       reply_deadline=time.time() + 3600))
    record = await _settled_receipt(bot, other)
    assert record['status'] == 'settled' and record['reply'] == 'pong'
    assert not record.get('late_reply_at')
    assert await sweep_late_replies(bot.authority) == 0


@pytest.mark.asyncio
async def test_a_receipt_with_no_sender_budget_is_never_delivered_late(bot):
    """An older build's admission (or a no-cap sender) pins no deadline: nothing is due."""
    from gateway.session_bot import deliver

    other = 'b' * 32
    await deliver(bot.connection, dict(id=other, profile='default', message='ping', author=AUTHOR))
    record = await _settled_receipt(bot, other)
    assert record['status'] == 'settled'
    assert not record.get('late_reply_at')
    assert await sweep_late_replies(bot.authority) == 0


@pytest.mark.asyncio
async def test_a_peer_qualified_or_unserved_author_is_never_delivered_late(bot):
    from gateway.session_bot import deliver

    peer = 'c' * 32
    await deliver(bot.connection, dict(id=peer, profile='default', message='ping',
                                       author={"id": "bot:conn/alpha", "name": "alpha", "is_bot": True},
                                       reply_deadline=time.time() - 100))
    record = await _settled_receipt(bot, peer)
    assert record['status'] == 'settled' and not record.get('late_reply_at')
    assert _author_local_profile(record) is None
    ghost = 'd' * 32
    await deliver(bot.connection, dict(id=ghost, profile='default', message='ping',
                                       author={"id": "bot:ghost", "name": "ghost", "is_bot": True},
                                       reply_deadline=time.time() - 100))
    record = await _settled_receipt(bot, ghost)
    assert record['status'] == 'settled' and not record.get('late_reply_at')
    assert _author_local_profile(record) == 'ghost'  # resolvable, but not on this install's roster


@pytest.mark.asyncio
async def test_the_sweep_delivers_a_receipt_that_lapsed_after_its_settle_hook(bot):
    """The sender was not answerable (or the stamp lost) when the receipt settled: the housekeeping
    sweep refreshes it, delivers the answer and stamps it, exactly once."""
    from gateway.session_bot import deliver

    other = 'e' * 32
    await deliver(bot.connection, dict(id=other, profile='default', message='ping', author=AUTHOR,
                                       reply_deadline=time.time() + 3600))
    record = await _settled_receipt(bot, other)
    assert record['status'] == 'settled' and not record.get('late_reply_at')
    with live._locked(bot.home) as root:
        lapsed = live._read(root / f'{other}.json')
        assert lapsed is not None
        lapsed['reply_deadline'] = time.time() - 100
        live._write(root / f'{other}.json', lapsed)
    assert await sweep_late_replies(bot.authority) == 1
    stamped = await _receipt(bot, other)
    assert stamped.get('late_reply_at')
    late = [r for r in _admission_rows(bot) if r['request_id'] == late_reply_identity(other)]
    assert len(late) == 1 and 'pong' in late[0]['payload']['text']
    assert await sweep_late_replies(bot.authority) == 0


@pytest.mark.asyncio
async def test_an_unservable_author_leaves_the_receipt_unstamped_for_a_retry(bot, monkeypatch):
    """A fabricated due receipt whose author profile is not on this install's roster: no admission,
    no stamp — startup recovery and the sweep retry where possible."""
    from pathlib import Path

    monkeypatch.setattr(live, "find_canonical_live_owner", lambda home: None)
    record = dict(status='settled', reply='x', delivery_id='9' * 32, profile_home=str(bot.home),
                  session_id=bot.chat, admission_id='adm-fake', message='ping', waiter_gone_at=time.time(),
                  author={"id": "bot:ghost", "name": "ghost", "is_bot": True})
    assert await deliver_late_reply_if_due(bot.authority, Path(bot.home), record) is False
    assert not record.get('late_reply_at')
    assert live.read_delivery_result(bot.home, '9' * 32) is None