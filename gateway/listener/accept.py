"""Isolated Linux accept loop. No Hermes imports, profile, application state or HTTP parsing."""

import os
import selectors
import socket
import sys


def serve(owner: socket.socket) -> None:
    # The socketpair is also the lease: EOF (owner gone) and a planned retirement both end it.
    owner.sendall(b"ready:2")
    msg, fds, _, _ = socket.recv_fds(owner, 16, 1, socket.MSG_CMSG_CLOEXEC)
    if msg != b"go" or not fds:
        for fd in fds:
            os.close(fd)
        return
    with socket.socket(fileno=fds[0]) as listener, selectors.DefaultSelector() as selector:
        listener.setblocking(False)
        selector.register(owner, selectors.EVENT_READ)
        selector.register(listener, selectors.EVENT_READ)
        owner.sendall(b"ok:2")
        while True:
            for key, _ in selector.select():
                if key.fileobj is owner:
                    if owner.recv(16) == b"lend":
                        socket.send_fds(owner, [b"l"], [listener.fileno()])
                        continue
                    return
                try:
                    conn, _ = listener.accept()
                except (BlockingIOError, ConnectionAbortedError):
                    # Both generations can see the same readiness event during a hot replacement.
                    continue
                with conn:
                    socket.send_fds(owner, [b"c"], [conn.fileno()])


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as lease:
        serve(lease)
