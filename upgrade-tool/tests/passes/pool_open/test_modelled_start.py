"""Auth writer side effects require the modelled start fact."""

from dataclasses import replace
from stat import S_IMODE

import pytest
from test_pool_open import execute
from test_review_repairs import put, view

from hermes_upgrade.lib.writers import POSIX
from hermes_upgrade.passes.machine import Machine


def identity(path):
    info = path.stat()
    return path.read_bytes(), info.st_ino, S_IMODE(info.st_mode), info.st_mtime_ns


@pytest.mark.parametrize("start", [True, False, None])
@pytest.mark.parametrize("changed", [True, False])
@pytest.mark.parametrize("installed", [False, True])
def test_auth_save_mode(tmp_path, start, changed, installed):
    # v2026.8.13:hermes_cli/auth.py:1328-1352, v1.0.2:767-782: the saved image is
    # 0600; eligible parent is 0700 only on an actual save with a proved start (P-6).
    # v2026.9.21:hermes_constants.py:868-886 excludes the install tree.
    root = tmp_path / "home"
    auth = root / "auth.json"
    row = {"id": "a", "priority": 4 if changed else 0}
    put(auth, {"providers": {}, "credential_pool": {"anthropic": [row]}})
    root.chmod(0o750)
    auth.chmod(0o640)
    if S_IMODE(auth.stat().st_mode) != 0o640:
        pytest.skip("filesystem does not expose POSIX permission bits")
    before = identity(auth)
    machine = replace(Machine.current(), platform=POSIX, inside_install_tree=lambda _: installed)
    result, skipped = execute(root, "0.21.3", "0.21.4", machine=machine, modeled_start=start)
    assert not result.owed and skipped == [not changed]
    assert S_IMODE(root.stat().st_mode) == (0o700 if start and changed and not installed else 0o750)
    if changed:
        assert S_IMODE(auth.stat().st_mode) == 0o600
    else:
        assert identity(auth) == before


@pytest.mark.parametrize("start", [True, False, None])
@pytest.mark.parametrize("has_seed", [True, False])
def test_store_creation_requires_start_and_tagged_seed(tmp_path, start, has_seed):
    # v2026.9.21:agent/credential_pool.py:2866-2936,2985-3057 seeds the
    # source and saves only when the loaded pool changes; auth.py:709-729 writes 0600.
    auth = tmp_path / "auth.json"
    if has_seed:
        (tmp_path / ".env").write_bytes(b"OPENROUTER_API_KEY=PLACEHOLDER-A\nOPENAI_API_KEY=PLACEHOLDER-B\n")
    result, _ = execute(tmp_path, "0.21.3", "0.21.4", modeled_start=start)
    if has_seed and start is True:
        assert not result.owed
        pool = view(auth)["credential_pool"]
        assert [row["source"] for row in pool["openrouter"]] == ["env:OPENROUTER_API_KEY"]
        assert pool["openai-api"]
    else:
        assert not auth.exists()
        if has_seed:
            (owed,) = result.owed
            assert "auth.json" in owed.message and "next start" in owed.message
            assert "PLACEHOLDER" not in owed.message
        else:
            assert not result.owed
