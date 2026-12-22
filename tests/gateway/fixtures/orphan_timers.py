"""Drive the orphan-close timer without waiting for wall time."""
from gateway import session_viewer_close


def capture_timers(monkeypatch):
    armed = []

    def call_later(loop, delay, callback):
        armed.append((delay, callback))
        return loop.call_later(3600, callback)

    monkeypatch.setattr(session_viewer_close, '_call_later', call_later)
    return armed
