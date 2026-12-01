"""Defer success notifications until the owning gateway publishes the reply."""
from contextlib import contextmanager
from contextvars import ContextVar
import logging
import threading

_gate = ContextVar("completion_notification_gate", default=None)
log = logging.getLogger(__name__)


class CompletionNotifications:
    def __init__(self):
        self.lock = threading.Lock()
        self.published = None
        self.callbacks = []

    @contextmanager
    def scope(self):
        token = _gate.set(self)
        try:
            yield
        finally:
            _gate.reset(token)

    def hold(self, callback):
        with self.lock:
            if self.published is True:
                return False
            if self.published is None and len(self.callbacks) < 64:
                self.callbacks.append(callback)
            return True

    def finish(self, *, published):
        with self.lock:
            if self.published is not None:
                return
            self.published = published
            callbacks, self.callbacks = self.callbacks, []
        if published:
            for callback in callbacks:
                try:
                    callback()
                except Exception as exc:
                    log.warning("Completion notification callback failed (%s)", type(exc).__name__)


def hold_until_published(callback):
    gate = _gate.get()
    return gate.hold(callback) if gate is not None else False
