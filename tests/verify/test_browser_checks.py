"""Browser acceptance checks bound to the verify recipe judge the page, not the tests."""

import importlib
import json
import sys

from agent.verify.recipes import Recipe
from agent.verify.runner import run_verify
from tests.loopback_ports import listen_port as _free_port


class ScriptedPage:
    """A page whose content changes on click; records every action the check took."""

    def __init__(self, screens, on_click):
        self.screens, self.on_click, self.screen, self.actions = screens, on_click, "start", []

    def navigate(self, url):
        self.actions.append(("goto", url))

    def evaluate(self, expression):
        if "JSON.stringify" in expression:  # the page snapshot
            return json.dumps({"url": f"http://app/{self.screen}", **self.screens[self.screen]})
        if expression.startswith("!!document.querySelector("):
            return True
        if ".click()" in expression:
            self.actions.append(("click", expression))
            self.screen = self.on_click.get(self.screen, self.screen)
        elif "el.value" in expression:
            self.actions.append(("fill", expression))
        return False

    def set_viewport(self, width, height):
        pass

    def screenshot(self, path):
        pass

    def close(self):
        pass


def _verify_with_page(tmp_path, monkeypatch, page, checks):
    (tmp_path / "index.html").write_text("<div id=root></div>", encoding="utf-8")
    try:  # the scripted page stands in for Chromium; a build without browser checks ignores them
        monkeypatch.setattr(importlib.import_module("agent.verify.browser_checks"), "launch_chromium", lambda: page)
    except ImportError:
        pass
    port = _free_port()
    recipe = Recipe.from_dict({
        "name": "site", "test": ["true"], "start": f"{sys.executable} -m http.server {port} --bind 127.0.0.1",
        "port": port, "browserChecks": checks,
    })
    assert recipe is not None
    return run_verify(tmp_path, recipe, ready_timeout=20)


def test_blank_page_fails_the_run_even_though_the_tests_pass(tmp_path, monkeypatch):
    page = ScriptedPage({"start": {"text": "  \n", "password": False, "media": False}}, {})
    result = _verify_with_page(tmp_path, monkeypatch, page, [
        {"name": "home shows the welcome", "route": "/", "expect": {"text": "Welcome"}}])

    assert all(p.ok for p in result.phases) and result.readiness.ready
    assert not result.ok
    assert [(b.status, "blank" in b.reason) for b in result.browser] == [("failed", True)]


def test_unexpected_sign_in_page_pauses_before_typing_or_submitting(tmp_path, monkeypatch):
    page = ScriptedPage(
        {"start": {"text": "Shop", "password": False, "media": False},
         "login": {"text": "Sign in", "password": True, "media": False}},
        {"start": "login"},
    )
    result = _verify_with_page(tmp_path, monkeypatch, page, [{
        "name": "checkout", "route": "/",
        "steps": [{"click": "#checkout"}, {"fill": "#email", "value": "a@example.com"}, {"click": "#submit"}],
        "expect": {"text": "Order placed"},
    }])

    assert not result.ok
    [check] = result.browser
    assert check.status == "blocked" and "sign-in" in check.reason
    assert check.steps_run == 1
    assert [kind for kind, _ in page.actions if kind != "goto"] == ["click"]  # no fill, no submit
