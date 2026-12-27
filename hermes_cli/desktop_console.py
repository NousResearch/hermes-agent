"""Keep Windows console backpressure off the packaged desktop startup path."""

import logging
import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager

from hermes_cli.stdio import tolerate_lost_stdout

logger = logging.getLogger("hermes_cli.desktop")


def desktop_launch_notice(message: str, *, source_mode: bool = False) -> None:
    if sys.platform == "win32" and not source_mode:
        # setup_logging() uses an async queue and rotating, redacted files.
        logger.info(message)
    else:
        print(message)


@contextmanager
def desktop_console_output(*, source_mode: bool):
    """Drain packaged Windows stdout/stderr into the existing rotating logs.

    Inheriting the console lets an unresponsive console host/profiler block
    Electron's synchronous startup messages before it can create a window.
    Keep source launches interactive and preserve subprocess.run's lifecycle
    and exit-code handling. Read bounded lines so output cannot grow a buffer
    without limit, and never wait indefinitely on a descendant's open pipe.
    """
    if sys.platform != "win32" or source_mode:
        yield {}
        return

    def drain(read_fd, level):
        with os.fdopen(read_fd, "rb") as stream:
            # Decode/redact complete records, not arbitrary pipe-read fragments.
            # Discard an oversized line in full: even its prefix may be a secret.
            limit = 128 * 1024
            while data := stream.readline(limit + 1):
                if len(data) > limit:
                    while data and not data.endswith(b"\n"):
                        data = stream.readline(8192)
                    logger.log(level, "[desktop] [oversized line omitted]")
                else:
                    logger.log(level, "[desktop] %s", data.decode("utf-8", errors="replace").rstrip())

    streams = {}
    readers = []
    try:
        # Keep diagnostics visible even when ordinary INFO output is disabled.
        for name, level in (("stdout", logging.INFO), ("stderr", logging.ERROR)):
            read_fd, write_fd = os.pipe()
            streams[name] = write_fd
            reader = threading.Thread(
                target=drain, args=(read_fd, level), name=f"desktop-console-{name}", daemon=True,
            )
            try:
                reader.start()
            except BaseException:
                os.close(read_fd)
                raise
            readers.append(reader)
        yield streams
    finally:
        for write_fd in streams.values():
            os.close(write_fd)
        deadline = time.monotonic() + 1
        for reader in readers:
            reader.join(timeout=max(0, deadline - time.monotonic()))


@tolerate_lost_stdout
def tell_after_ctrl_c(message: str) -> None:
    """Print to whoever is still there: the same Ctrl-C ends `| tee log`."""
    print(message)


def run_attached(command: list[str], **popen_kwargs) -> int:
    """Run the app in the foreground and return its exit code; raise KeyboardInterrupt if Ctrl-C closed it.

    subprocess.run SIGKILLs its child 250 ms after Ctrl-C, but the app may first ask about running chats.
    Here the first Ctrl-C leaves that to the app, the second closes it without an answer and the third kills it.
    """
    app = subprocess.Popen(command, **popen_kwargs)
    presses = 0

    def on_ctrl_c(_signum, _frame):
        nonlocal presses
        presses += 1
        if presses == 1:
            raise KeyboardInterrupt  # Ends the wait below, once the app has quit or after 250 ms.
        if presses == 2:
            app.terminate()
        else:
            app.kill()

    previous = signal.getsignal(signal.SIGINT)
    if previous is signal.default_int_handler:  # Otherwise it is ignored, as under nohup, for the app too.
        signal.signal(signal.SIGINT, on_ctrl_c)
    try:
        return app.wait()  # health: allow HX006 -- the app stays open for as long as the user wants
    except KeyboardInterrupt:
        if app.poll() is None:
            app.send_signal(signal.SIGINT)  # In case only this process got the first one.
            tell_after_ctrl_c("\n→ Waiting for Hermes Desktop to close. If it asks first, answer in its window, "
                              "or press Ctrl-C again to close it anyway.")
        while app.poll() is None:  # A blocking wait can miss a signal that arrives just before it starts.
            time.sleep(0.1)
        raise
    finally:
        signal.signal(signal.SIGINT, previous)
