"""``hermes doctor`` names cache-root dirs that no pruner covers once they are big enough."""

import pytest

from hermes_cli.doctor_state import unpruned_cache_hogs


def test_unpruned_cache_hogs_skips_pruned_dirs_and_small_entries(tmp_path):
    cache = tmp_path / "cache"
    for name in ("scratch", "terminal", "campaign-x", "web"):
        (cache / name).mkdir(parents=True)
        with open(cache / name / "blob", "wb") as fh:
            fh.truncate(2048)
            fh.write(b"x" * 2048)
    hogs = unpruned_cache_hogs(tmp_path, min_bytes=1024)
    assert {name for name, _ in hogs} == {"campaign-x", "web"}
    assert not unpruned_cache_hogs(tmp_path, min_bytes=1 << 20)
    assert all(size >= 2048 for _, size in hogs)


@pytest.mark.platforms("windows")
def test_cache_size_excludes_project_junctions(tmp_path):
    import _winapi

    project = tmp_path / "project"
    project.mkdir()
    (project / "external").write_bytes(b"not cache data")
    cache = tmp_path / "cache"
    store = cache / "pnpm" / "store"
    store.mkdir(parents=True)
    (store / "local").write_bytes(b"abc")
    _winapi.CreateJunction(str(project), str(store / "project"))
    _winapi.CreateJunction(str(project), str(cache / "linked"))

    assert unpruned_cache_hogs(tmp_path, min_bytes=1) == [("pnpm", 3)]
