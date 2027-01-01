"""``drive_preview action=upload``: which files reach which site, and when the user is asked."""

import hashlib
import json
import os

import pytest

from approval import gate
from tools import preview_upload
from tools.drive_preview_tool import drive_preview_tool

PAGE = "https://play.example:8443/app?id=1"
ORIGIN = "https://play.example:8443"


@pytest.fixture
def app(monkeypatch):
    """A Desktop that finds the target on PAGE and takes every upload."""
    class App(list):
        answer = {"success": True, "url": PAGE}

        def __call__(self, payload):
            self.append(payload)
            return json.dumps(self.answer)

        @property
        def sent(self):
            return [payload["upload"] for payload in self if "upload" in payload]

    return App()


@pytest.fixture
def asked(monkeypatch):
    """Answers the approval prompt with ``asked.answer`` and keeps what the user was shown."""
    class Asked(list):
        answer = "once"

    seen = Asked()

    def prompt(command, description, *args, **kwargs):
        seen.append((command, description))
        return seen.answer

    monkeypatch.setattr(gate, "_is_interactive_cli", lambda: True)
    monkeypatch.setattr(gate, "prompt_dangerous_approval", prompt)
    return seen


@pytest.fixture
def listed(monkeypatch):
    def set_dirs(*dirs):
        monkeypatch.setattr(preview_upload, "load_config_readonly",
                            lambda: {"desktop": {"preview_upload_dirs": [str(d) for d in dirs]}})
    return set_dirs


@pytest.fixture
def icon(tmp_path):
    folder = tmp_path / "release"
    folder.mkdir()
    path = folder / "notes.txt"
    path.write_text("first release")
    return path


def upload(app, *paths, **target):
    return json.loads(drive_preview_tool(
        action="upload", paths=[str(path) for path in paths], callback=app, **(target or {"ref": "@e4"})))


def test_the_user_is_asked_with_the_site_and_the_files_then_the_page_gets_them(app, asked, icon):
    other = icon.with_name("more.txt")
    other.write_text("more")

    assert upload(app, other, icon)["success"]

    (shown, question), = asked
    assert ORIGIN in question and str(icon) in shown and str(other) in shown
    assert app[0] == {"action": "upload", "ref": "@e4"}
    assert app.sent == [{"origin": ORIGIN, "files": [
        {"path": os.path.realpath(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for path in (other, icon)]}]


def test_a_declined_upload_sends_nothing(app, asked, icon):
    asked.answer = "deny"
    assert "error" in upload(app, icon)
    assert app.sent == []


def test_nobody_to_ask_sends_nothing(app, icon, monkeypatch):
    monkeypatch.setattr(gate, "_presence", lambda callback: (callback, False, False, False))
    monkeypatch.setattr(gate, "_unattended_scan", lambda: ([], None))
    assert "preview_upload_dirs" in upload(app, icon)["error"]
    assert app.sent == []


def test_an_answer_for_the_session_covers_that_folder_and_site_only(app, asked, icon, tmp_path):
    asked.answer = "session"
    upload(app, icon)
    upload(app, icon)
    assert len(asked) == 1

    elsewhere = tmp_path / "notes.txt"
    elsewhere.write_text("x")
    upload(app, elsewhere)
    assert len(asked) == 2

    app.answer = {"success": True, "url": "https://other.example/"}
    upload(app, icon)
    assert len(asked) == 3


def test_a_listed_folder_is_not_asked_about_but_a_link_out_of_it_is(app, asked, listed, icon, tmp_path):
    listed(icon.parent)
    assert upload(app, icon)["success"]
    assert asked == []

    outside = tmp_path / "private.txt"
    outside.write_text("private")
    link = icon.with_name("link.txt")
    link.symlink_to(outside)
    upload(app, link)
    assert str(outside) in asked[0][0]


@pytest.mark.parametrize("folder", ["/", "~", "release", ""])
def test_a_folder_that_holds_everything_or_is_relative_lists_nothing(app, asked, listed, icon, folder, monkeypatch):
    monkeypatch.setenv("HOME", str(icon.parent))
    monkeypatch.chdir(icon.parent.parent)
    listed(folder)
    upload(app, icon)
    assert len(asked) == 1


def test_credentials_and_the_hermes_home_never_go_even_from_a_listed_folder(app, asked, listed, icon, monkeypatch):
    home = icon.parent / "hermes"
    (home / "cache").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    listed(icon.parent)
    secrets = [icon.with_name(".env"), icon.with_name("id_ed25519"), home / "cache" / "note.txt"]
    for path in secrets:
        path.write_text("x")
        assert "Nothing was uploaded" in upload(app, path)["error"], path
    assert app == [] and asked == []


def test_bad_paths_never_reach_the_page(app, asked, icon):
    for paths in ([], ["notes.txt"], [icon.parent], [icon.with_name("gone.txt")], [icon, icon.with_name("gone.txt")]):
        assert "error" in upload(app, *paths), paths
    assert "ref" in json.loads(drive_preview_tool(action="upload", paths=[str(icon)], callback=app))["error"]
    assert app == [] and asked == []


def test_a_wrong_target_is_reported_without_asking(app, asked, icon):
    app.answer = {"success": False, "error": "No element matches #x."}
    assert upload(app, icon, selector="#x") == app.answer
    assert asked == [] and app.sent == []


@pytest.mark.parametrize("url", ["file:///tmp/a.html", "about:blank", "https://[bad", None])
def test_files_only_go_to_web_pages(app, asked, icon, url):
    app.answer = {"success": True, "url": url}
    assert "http and https" in upload(app, icon)["error"]
    assert asked == [] and app.sent == []


def test_the_origin_is_written_the_way_chromium_writes_it():
    assert [preview_upload._web_origin(url) for url in (
        "https://Play.Example:443/a", "http://localhost:3000", "http://user:pw@[::1]:80/")] == [
            "https://play.example", "http://localhost:3000", "http://[::1]"]
