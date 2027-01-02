"""Pre-input checks for run_steps and program segments."""

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar

_delivery: ContextVar[Callable[[], None] | None] = ContextVar("queued_input_fence", default=None)


class InputInterrupted(Exception):
    """Stop a sequence without discarding receipts for earlier inputs."""


def interrupted() -> bool:
    # Turn cleanup can clear the thread signal while a driver call is still returning.
    from tools.context import call_abandoned, is_interrupted  # health: allow PLC0415 -- keep tools.context out of computer_use import
    event = call_abandoned.get()
    return is_interrupted() or (event is not None and event.is_set())


def can_keep_receipt(report) -> bool:
    """Only a stopped or delivered input without an unpublished AX read can stand alone."""
    if report.get("live_ax_reads") or report.get("binding") == "live_ax":
        return False
    return bool(report.get("completed") or report.get("error"))


def check_interrupt() -> None:
    if interrupted():
        raise InputInterrupted("Input interrupted. Inspect the current state; do not replay the sequence.")


def input_fence(fence):
    def check():
        fence()
        check_interrupt()

    return check


@contextmanager
def queued_input(fence):
    """Keep the turn's fence available through synchronous driver recovery, not later calls."""
    token = _delivery.set(input_fence(fence))
    try:
        yield
    finally:
        _delivery.reset(token)


def before_send(name: str) -> None:
    check = _delivery.get()
    if check is not None and name != "mouse_button_up":
        check()


def raise_for_bind(backend, target, fence):
    """An interrupted raise leaves the bind uncommitted, like a stop before focus."""
    try:
        with queued_input(fence):
            check_interrupt()
            return backend.bring_to_front(**target)
    except InputInterrupted:
        return None


def send_gesture(backend, step, fence):
    target = backend._last_target

    def gesture_fence():
        fence()
        if not target or not backend.gesture_focused(target):
            raise RuntimeError("Cannot confirm focus on this window; stop the gesture and inspect it.")
        fence()
        check_interrupt()

    def before_input():
        gesture_fence()
        # Capability checks can outlast the turn. Keep the page guard until delivery.
        backend.notebook.invalidate()

    gesture_fence()
    if step["action"] == "move":
        return backend.move_cursor(*step["coordinate"], fence=before_input)
    return backend.drag_path(step["path"], before_input)
