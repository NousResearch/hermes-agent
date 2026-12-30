"""Whether endpoint discovery may narrow a same-owner ``gateway.lock`` to 0600: one decision per
discovery request, taken for the home the request was asked about and held for everything below it.

This is its own module because a running gateway can hold ``gateway_service_owner``,
``gateway_runtime_discovery``, ``gateway_runtime`` or ``gateway.control_resolve`` from before
``hermes update`` and import the others afterwards. None of them may then need a name another one
gained later: they import the decision from here, a module no older process has cached, and this
module uses from them only names that existed before it (``gateway_service_owner._operation`` and
``foreign_service_home_account``). A reload of any of them leaves the held decision in place.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Iterator

_HELD: ContextVar[bool | None] = ContextVar("gateway_lock_repair", default=None)


def may_repair_lock(home: str | Path) -> bool:
    """No when this service operation judged *home*, or any home it adopted, another account's (or
    could not confirm whose): the decision belongs to the command, not to whatever path a lock
    resolves to (an overlay lock's target home has no record of its own). Outside an operation (a
    running gateway, a client) a same-owner lock is repaired, as before."""
    from hermes_cli import gateway_service_owner as owner
    operation = owner._operation.get()
    if operation is None:
        return True
    # The previous release's operation keeps adopted homes' accounts in ``foreign_homes`` instead.
    accounts = [account for account, _referent in getattr(operation, "unit_homes", {}).values()]
    if any(accounts) or any(getattr(operation, "foreign_homes", {}).values()):
        return False
    return owner.foreign_service_home_account(home) is None


def decided(home: str | Path, repair: bool | None) -> bool:
    """*repair* as passed; else the held decision; else ``may_repair_lock(home)``. A caller loaded
    before *repair* existed thus gets the request's decision, or the one for the home it gave."""
    if repair is None:
        repair = _HELD.get()
    return may_repair_lock(home) if repair is None else repair


@contextmanager
def holding(repair: bool) -> Iterator[bool]:
    """Hold *repair* for the discovery calls made inside."""
    token = _HELD.set(repair)
    try:
        yield repair
    finally:
        _HELD.reset(token)


@contextmanager
def lock_decision(home: str | Path) -> Iterator[bool]:
    """The request's decision: the outermost entry takes it for the home it was asked about, before
    any overlay is resolved; nested entries (``ensure``'s discoveries of the resolved owner home, a
    caller resolving then discovering) reuse it instead of judging a path."""
    held = _HELD.get()
    if held is not None:
        yield held
        return
    with holding(may_repair_lock(home)) as repair:
        yield repair
