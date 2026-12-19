"""deliver_wake threads proven receipt-absence onto WakeNotAccepted.permanent (t_cbbb4f4c).

wake.py's AuthorityRefusal→WakeNotAccepted mapping left ``permanent`` False for every refusal, so
the kanban notifier's rewind branch could not distinguish a startup queue-full (retry) from a
receipt that can never exist (retry forever = the wake-rewind livelock). The mapping now honors
``field='receipt_row_absent'`` — the same proven-final contract run_notifications proves via
refusal_proven_permanent — and nothing else: storage_unavailable without the field (corrupt row,
transient fault) must stay retryable.
"""
import pytest

from gateway.config import Platform
from gateway.session import SessionSource
from gateway.wake import WakeNotAccepted, deliver_wake
from persistence.core.errors import AuthorityRefusal


class _Adapter:
    """Push-capable (no supports_async_delivery declaration) with a gateway runner."""

    def __init__(self):
        self.gateway_runner = object()  # drain probe reads _draining off it: absent → not draining


def _source():
    return SessionSource(platform=Platform.TELEGRAM, chat_id="42", user_id="42", chat_type="dm")


async def _route_refusal(exc):
    async def admit_route_wake(runner, adapter, source, text, kind, extra):
        raise exc

    return admit_route_wake


@pytest.mark.asyncio
@pytest.mark.parametrize("field,expect_permanent", [
    ("receipt_row_absent", True),   # proven absent: no retry can mint the row
    (None, False),                  # transient storage fault stays retryable
    ("route", False),               # any other field: not the proven-absent class
])
async def test_receipt_absence_marks_wake_permanent(monkeypatch, field, expect_permanent):
    from gateway import session_automation

    refusal = AuthorityRefusal("storage_unavailable", field=field)
    monkeypatch.setattr(session_automation, "admit_route_wake",
                        await _route_refusal(refusal))
    with pytest.raises(WakeNotAccepted) as raised:
        await deliver_wake(_Adapter(), text="wake up", session_id="sid-1", source=_source())
    assert raised.value.reason == "storage_unavailable"
    assert bool(raised.value.permanent) is expect_permanent
