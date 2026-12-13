"""Keep the loop's best-effort token totals for individual offloaded UI reads."""
import threading

_scope = threading.local()


def interactive_read_active() -> bool:
    return getattr(_scope, "active", False)


def interactive_read(read, /, *args, **kwargs):
    """Run inside the worker, not around an await or a task that may spawn other work."""
    previous = interactive_read_active()
    _scope.active = True
    try:
        return read(*args, **kwargs)
    finally:
        _scope.active = previous
