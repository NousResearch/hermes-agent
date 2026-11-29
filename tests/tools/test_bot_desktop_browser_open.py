"""A link clicked in a bot's chat opens one tab in that profile's Screen browser, never replacing a tab."""

from __future__ import annotations

import pytest

from tests.bot_desktop_lease import reset_lease
from tools.bot_desktop import browser, lease, placement, runtime


@pytest.fixture(autouse=True)
def _fresh_lease():
    reset_lease()
    yield
    reset_lease()


@pytest.fixture
def gateway_screen(monkeypatch):
    monkeypatch.setattr(placement, "resolve", lambda: placement.Placement(placement.GATEWAY, "local"))
    monkeypatch.setattr(runtime, "start", lambda: None)
    monkeypatch.setattr(browser, "ensure_running", lambda: 9222)
    monkeypatch.setattr(browser, "_check_link_url", lambda url: None)


def test_open_url_reveals_the_tab_that_already_shows_the_link(monkeypatch, gateway_screen):
    calls = []

    def request(port, path, **kw):
        calls.append((port, path, kw))
        return [{"id": "owned-tab", "type": "page", "url": "https://example.com/one"}] if path == "/json/list" else {}

    monkeypatch.setattr(browser, "_screen_cdp_request", request)
    assert browser.open_url("https://example.com/one") == {
        "url": "https://example.com/one", "target_id": "owned-tab", "reused": True}
    assert calls == [(9222, "/json/list", {}), (9222, "/json/activate/owned-tab", {})]


def test_open_url_adds_a_new_tab_without_navigating_an_existing_one(monkeypatch, gateway_screen):
    calls = []

    def request(port, path, **kw):
        calls.append((path, kw))
        return ([{"id": "existing", "type": "page", "url": "https://example.com/old"}]
                if path == "/json/list" else {"id": "new"})

    monkeypatch.setattr(browser, "_screen_cdp_request", request)
    result = browser.open_url("https://example.com/new?a=1&b=2")
    assert result["target_id"] == "new" and result["reused"] is False
    assert calls == [("/json/list", {}),
                     ("/json/new?https%3A%2F%2Fexample.com%2Fnew%3Fa%3D1%26b%3D2", {"method": "PUT"})]


@pytest.mark.parametrize("url", ["file:///etc/passwd", "javascript:alert(1)", "https://user:pw@example.com/",
                                 "https://exa mple.com/", "https://example.com:notaport/"])
def test_open_url_refuses_unsafe_urls_before_anything_starts(monkeypatch, url):
    touched = []
    monkeypatch.setattr(runtime, "start", lambda: touched.append("start"))
    with pytest.raises(ValueError):
        browser.open_url(url)
    assert touched == []


def test_open_url_refuses_cloud_metadata(monkeypatch):
    touched = []
    monkeypatch.setattr(runtime, "start", lambda: touched.append("start"))
    with pytest.raises(ValueError):
        browser.open_url("http://169.254.169.254/latest/meta-data")
    assert touched == []


def test_open_url_refuses_a_sandbox_screen_instead_of_using_the_host_browser(monkeypatch):
    touched = []
    monkeypatch.setattr(browser, "_check_link_url", lambda url: None)
    monkeypatch.setattr(placement, "resolve", lambda: placement.Placement(placement.TERMINAL, "docker"))
    monkeypatch.setattr(runtime, "start", lambda: touched.append("start"))
    with pytest.raises(RuntimeError, match="sandbox Screen"):
        browser.open_url("https://example.com/")
    assert touched == []


def test_a_takeover_during_tab_discovery_prevents_any_tab_change(monkeypatch, gateway_screen):
    calls = []

    def request(port, path, **kw):
        calls.append(path)
        lease.acquire("takeover-during-read")
        return []

    monkeypatch.setattr(browser, "_screen_cdp_request", request)
    with pytest.raises(lease.HumanHasControl):
        browser.open_url("https://example.com/new")
    assert calls == ["/json/list"]
    assert lease.get().holder == lease.HUMAN


def test_open_url_refuses_while_a_human_holds_the_screen(monkeypatch):
    lease.acquire("another-human")
    touched = []
    monkeypatch.setattr(runtime, "start", lambda: touched.append("start"))
    with pytest.raises(lease.HumanHasControl):
        browser.open_url("https://example.com/new")
    assert touched == []
    assert lease.get().holder == lease.HUMAN


def test_ensure_running_attaches_to_the_running_profile_browser(monkeypatch, tmp_path):
    from tools import browser_launcher

    monkeypatch.setattr(browser, "profile_dir", lambda: tmp_path / "jar")
    monkeypatch.setattr(browser_launcher, "running_instance", lambda udd: (4321, "/devtools/browser/x", 99))
    monkeypatch.setattr(browser_launcher, "launch_chromium", lambda *a, **k: pytest.fail("must attach, not launch"))
    assert browser.ensure_running() == 4321


def test_ensure_running_launches_on_the_agents_shared_profile_key(monkeypatch, tmp_path):
    from tools import browser_launcher, browser_session

    monkeypatch.setattr(browser, "profile_dir", lambda: tmp_path / "jar")
    monkeypatch.setattr(browser_launcher, "running_instance", lambda udd: None)
    monkeypatch.setattr(browser_session, "_bot_desktop_target",
                        lambda: ("profile:jar", {"user_data_dir": "jar", "ephemeral": False}))
    seen = []

    class Launched:
        http_url = "http://127.0.0.1:5555"

    monkeypatch.setattr(browser_launcher, "launch_chromium",
                        lambda key, **kw: seen.append((key, kw)) or (Launched(), None))
    assert browser.ensure_running() == 5555
    assert seen == [("profile:jar", {"user_data_dir": "jar", "ephemeral": False})]


def test_ensure_running_needs_a_running_screen(monkeypatch, tmp_path):
    from tools import browser_launcher, browser_session

    monkeypatch.setattr(browser, "profile_dir", lambda: tmp_path / "jar")
    monkeypatch.setattr(browser_launcher, "running_instance", lambda udd: None)
    monkeypatch.setattr(browser_session, "_bot_desktop_target", lambda: None)
    with pytest.raises(RuntimeError, match="not running"):
        browser.ensure_running()
