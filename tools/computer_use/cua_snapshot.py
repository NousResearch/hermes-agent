"""Serialize preview snapshots with exact read/action transactions on older Mac drivers."""
from contextlib import contextmanager


@contextmanager
def snapshot_guard():
    # Driver 0.21 replaces accessibility tokens during every preview capture. Keep the fresh
    # Safari field read and its single write together; never retry a possibly delivered write.
    from bots.desktop.runtime import _flocked, state_dir
    directory = state_dir()
    directory.mkdir(parents=True, exist_ok=True)
    with _flocked(directory / "native-snapshot.lock"):
        yield
