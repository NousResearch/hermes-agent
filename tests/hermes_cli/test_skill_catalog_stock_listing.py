"""A providerless listing stays stock while a real installer is paused at move."""
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from hermes_constants import get_hermes_home
from tests.hermes_cli.test_skill_catalog_generic import _quarantine
from tests.hermes_cli.test_skill_catalog_http import client as http_client


def test_providerless_listing_during_paused_stock_install(http_client, monkeypatch):
    import tools.skills_hub_install as hub
    from hermes_cli.skill_catalog import installed
    from hermes_cli.skill_catalog.projection import Projection
    entered, resume = threading.Event(), threading.Event()
    move = hub.shutil.move

    def paused(*args, **kwargs):
        entered.set()
        assert resume.wait(10)
        return move(*args, **kwargs)

    home = get_hermes_home()
    volume = home / 'volume'
    volume.mkdir()
    (home / 'cache').symlink_to(volume, target_is_directory=True)
    quarantine = _quarantine(home)
    monkeypatch.setattr(hub.shutil, 'move', paused)
    bundle = SimpleNamespace(source='github', identifier='o/r/mine', trust_level='community',
                             metadata={}, files={'SKILL.md': ''})
    scan = SimpleNamespace(verdict='safe', scan_provenance=None)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(hub.install_from_quarantine, quarantine, 'mine', 'cat', bundle, scan)
        try:
            assert entered.wait(5)
            started = time.monotonic()
            response = http_client.get('/api/skills')
            elapsed = time.monotonic() - started
            assert response.status_code == 200, response.text
            assert elapsed < 2
            # Direct extension has no HTTP preflight: even a retained lock must
            # not be touched when the local catalog registry is empty.
            with Projection(home).transaction():
                rows = [{'name': 'local'}]
                assert installed.extend_installed_rows(rows) is rows
        finally:
            resume.set()
        pending.result(5)
    assert (home / 'skills/cat/mine/SKILL.md').is_file()
