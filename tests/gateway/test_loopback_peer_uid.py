"""``gateway.platforms._shared.loopback_peer_uid``: the owner of the client end of a loopback TCP
connection, read from ``/proc/net/tcp*``. A record no process owns (inode 0) has no owner, even
though the kernel prints uid 0 for it."""

from __future__ import annotations

import io
import os
import socket
import sys

import pytest

from gateway.platforms import _shared

_CLIENT, _SERVER = ("127.0.0.1", 12345), ("127.0.0.1", 9900)


def _row(state: str, uid: int, inode: int) -> str:
    """One ``/proc/net/tcp`` line for the client end of _CLIENT -> _SERVER, in the kernel's layout."""
    loop = int.from_bytes(socket.inet_aton("127.0.0.1"), sys.byteorder)
    return (f"   0: {loop:08X}:{_CLIENT[1]:04X} {loop:08X}:{_SERVER[1]:04X} {state} "
            f"00000000:00000000 00:00000000 00000000 {uid:5d}        0 {inode} 1 0000000000000000\n")


@pytest.mark.parametrize(("rows", "owner"), [
    ([_row("01", 0, 4242)], 0),                          # a live root-owned socket
    ([_row("01", 1000, 4242)], 1000),
    ([_row("06", 0, 0)], None),                          # TIME_WAIT: nobody owns it
    ([_row("05", 0, 0)], None),                          # orphaned FIN_WAIT2
    ([_row("06", 0, 0), _row("01", 1000, 4242)], 1000),  # an ownerless record does not hide a live one
], ids=["live-root", "live-user", "time-wait", "orphan-fin-wait2", "ownerless-then-live"])
def test_owner_comes_only_from_a_record_a_process_owns(monkeypatch, rows, owner):
    tables = {"/proc/net/tcp": "  sl  local_address rem_address   st ...\n" + "".join(rows)}

    def fake_open(path, *args, **kwargs):
        if path not in tables:
            raise FileNotFoundError(path)
        return io.StringIO(tables[path])

    monkeypatch.setattr(_shared, "open", fake_open, raising=False)
    assert _shared.loopback_peer_uid(_CLIENT, _SERVER) == owner


@pytest.mark.platforms("linux")
def test_a_closed_client_end_has_no_owner():
    """Once the client closes first its record lingers (FIN_WAIT2, then TIME_WAIT) with no owning
    process; the lookup must not report an owner for it."""
    with socket.create_server(("127.0.0.1", 0)) as listener:
        client = socket.create_connection(listener.getsockname())
        served, _ = listener.accept()
        ends = client.getsockname()[:2], listener.getsockname()[:2]
        assert _shared.loopback_peer_uid(*ends) == os.getuid()  # windows-footgun: ok — linux-only test
        client.close()
        served.close()
        assert _shared.loopback_peer_uid(*ends) is None
