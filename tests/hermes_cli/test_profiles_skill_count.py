"""Background skill-count refreshes behind the polled profile list (#114041)."""

from __future__ import annotations

import threading

from hermes_cli import profiles


def test_background_refreshes_walk_one_skill_tree_at_a_time(tmp_path, monkeypatch):
    """Each walk is CPU-bound Python: one per profile running at once competes with the
    server's event loop for the GIL."""
    homes = [tmp_path / "a", tmp_path / "b"]
    for home in homes:
        (home / "skills").mkdir(parents=True)
    guard, release, overlapped = threading.Lock(), threading.Event(), threading.Event()
    walking: list = []
    peaks: list[int] = []

    def walk(skills_dir):
        with guard:
            walking.append(skills_dir)
            peaks.append(len(walking))
            if len(walking) > 1:
                overlapped.set()
        release.wait(10)
        with guard:
            walking.remove(skills_dir)
        return 1

    monkeypatch.setattr(profiles, "_walk_skill_count", walk)
    before = set(threading.enumerate())
    for home in homes:
        profiles._cached_skill_count(home)
    refreshers = set(threading.enumerate()) - before
    overlapped.wait(2)  # an unserialized second walk shows up here
    release.set()
    for thread in refreshers:
        thread.join(10)

    assert peaks == [1, 1]
