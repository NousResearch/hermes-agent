"""Raw-mode process watcher child-process notices across profiles."""
import pytest

from tests.gateway.test_child_notice_profile_admission import OWNERS, run_process_watcher_case


@pytest.mark.asyncio
@pytest.mark.parametrize("surface_a", [True, False])
@pytest.mark.parametrize("owner", OWNERS)
@pytest.mark.parametrize("path,mode", [
    ("raw", "all"), ("raw", "result"), ("raw", "error"), ("raw", "concise"), ("raw", "off"),
])
async def test_process_watcher_raw_follows_the_owning_profile(
    monkeypatch, tmp_path, request, surface_a, owner, path, mode, private_db_probe_cleanup,
):
    await run_process_watcher_case(monkeypatch, tmp_path, request, surface_a, owner, path, mode)
