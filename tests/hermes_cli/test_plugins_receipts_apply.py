"""``plugins receipts restore --apply`` installs only the reviewed identity, through the real installer.

The receipts are served over smart HTTPS (``git http-backend`` behind a disposable test CA, trusted only
through ``GIT_SSL_CAINFO``) from synthetic local repositories, since a receipt origin must be an
``https://`` or ``ssh://`` remote and the installer's git runs with an isolated config.
"""

from __future__ import annotations

import json
import os
import ssl
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import hermes_yaml as yaml

from tests.fakes.providers.oauth_token_server import make_test_ca
from tests.pm._fixtures import client as client, isolated_python as isolated_python  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import


def _git(cwd: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True, encoding="utf-8")
    return result.stdout.strip()


def _commit(work: Path, name: str, note: str) -> str:
    (work / "plugin.yaml").write_text(yaml.safe_dump({"name": name, "version": "1.0.0", "note": note}),
                                      encoding="utf-8")
    (work / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
    _git(work, "add", ".")
    _git(work, "commit", "-qm", note)
    _git(work, "push", "-q", "origin", "HEAD:main")
    return _git(work, "rev-parse", "HEAD")


def _repo(root: Path, repo: str) -> Path:
    bare = root / "srv" / f"{repo}.git"
    _git(root, "init", "-q", "--bare", "-b", "main", str(bare))
    _git(bare, "config", "uploadpack.allowAnySHA1InWant", "true")
    work = root / "work" / repo
    _git(root, "init", "-q", "-b", "main", str(work))
    for key, value in (("user.email", "fixture@example.com"), ("user.name", "Fixture")):
        _git(work, "config", key, value)
    _git(work, "remote", "add", "origin", str(bare))
    return work


@pytest.fixture
def git_http(tmp_path, monkeypatch):
    """``https://127.0.0.1:<port>/`` serving every bare repo under ``tmp_path/srv``."""
    root = tmp_path / "srv"
    root.mkdir()
    ca = make_test_ca(tmp_path / "tls", ["127.0.0.1"])
    monkeypatch.setenv("GIT_SSL_CAINFO", str(ca.ca_pem))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _backend(self):
            path, _, query = self.path.partition("?")
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            env = {"PATH": os.environ["PATH"], "GIT_PROJECT_ROOT": str(root), "GIT_HTTP_EXPORT_ALL": "1",
                   "REQUEST_METHOD": self.command, "PATH_INFO": path, "QUERY_STRING": query,
                   "CONTENT_TYPE": self.headers.get("Content-Type", ""), "CONTENT_LENGTH": str(len(body)),
                   "REMOTE_ADDR": "127.0.0.1", "GIT_PROTOCOL": self.headers.get("Git-Protocol", "")}
            if self.headers.get("Content-Encoding"):
                env["HTTP_CONTENT_ENCODING"] = self.headers["Content-Encoding"]
            out = subprocess.run(["git", "http-backend"], input=body, env=env, capture_output=True,
                                 check=False).stdout
            head, _, payload = out.partition(b"\r\n\r\n")
            headers = [line.split(":", 1) for line in head.decode("latin-1").split("\r\n") if ":" in line]
            status = next((int(v.split()[0]) for k, v in headers if k.lower() == "status"), 200)
            self.send_response(status)
            for key, value in headers:
                if key.lower() != "status":
                    self.send_header(key, value.strip())
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        do_GET = do_POST = _backend

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(str(ca.leaf_pem), str(ca.leaf_key))
    server.socket = ctx.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"https://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


@pytest.fixture
def home(client, monkeypatch, tmp_path):
    from hermes_cli import plugins_cmd

    monkeypatch.setattr(plugins_cmd, "_scan_on_install_enabled", lambda: False)
    hermes_home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    return hermes_home


def _restore(tmp_path: Path, receipts: list, apply: bool = True) -> int:
    from hermes_cli.plugins_receipts import cmd_receipts_restore

    path = tmp_path / "receipts.json"
    path.write_text(json.dumps({"version": 1, "plugins": receipts}), encoding="utf-8")
    return cmd_receipts_restore(str(path), apply=apply)


def test_apply_installs_only_the_reviewed_name_and_revision(home, git_http, tmp_path, capsys):
    from hermes_cli.plugins_cmd_git import _read_install_metadata
    from hermes_cli.plugins_discovery import _get_enabled_plugins

    good = _repo(tmp_path, "good")
    good_sha = _commit(good, "good", "v1")
    moved = _repo(tmp_path, "moved")
    reviewed = _commit(moved, "moved", "reviewed")
    _commit(moved, "moved", "pushed after review")  # unpinned branch moved past the receipt
    renamed = _repo(tmp_path, "renamed")
    renamed_sha = _commit(renamed, "other-name", "v1")
    pinned = _repo(tmp_path, "pinned")
    pinned_sha = _commit(pinned, "pinned", "reviewed")
    _commit(pinned, "pinned", "newer")

    rc = _restore(tmp_path, [
        {"name": "good", "origin": f"{git_http}/good.git", "revision": good_sha, "scope": "enabled"},
        {"name": "moved", "origin": f"{git_http}/moved.git", "revision": reviewed},
        {"name": "renamed", "origin": f"{git_http}/renamed.git", "revision": renamed_sha},
        {"name": "norev", "origin": f"{git_http}/good.git"},
        {"name": "pinned", "origin": f"{git_http}/pinned.git", "revision": pinned_sha, "pinned": True},
    ])
    out = capsys.readouterr().out

    plugins = home / "plugins"
    rows = _read_install_metadata()
    assert rc == 1 and "Installed 2 of 4; not installed: moved, renamed." in out
    assert any("conflict" in line and "norev" in line and "missing revision" in line for line in out.splitlines())
    # Installed exactly at the reviewed commit; unpinned stays unpinned (still follows its branch).
    assert rows["good"]["revision"] == good_sha and rows["good"]["pinned"] is False
    assert rows["pinned"]["revision"] == pinned_sha and rows["pinned"]["pinned"] is True
    # Refused before any side effect: no tree, no record, nothing left in the plugins dir.
    assert sorted(p.name for p in plugins.iterdir() if not p.name.startswith(".")) == ["good", "pinned"]
    assert set(rows) == {"good", "pinned"}
    # Wanted scope "enabled" is never applied unasked (non-interactive: the enable prompt answers no).
    assert not (_get_enabled_plugins() or set()) & {"good", "pinned"}

    # A second apply never overwrites: everything is a match now, and the refusals still fail.
    (plugins / "good" / "local.txt").write_text("mine", encoding="utf-8")
    rc = _restore(tmp_path, [{"name": "good", "origin": f"{git_http}/good.git", "revision": good_sha}])
    assert rc == 0 and "Installed 0 of 0." in capsys.readouterr().out
    assert (plugins / "good" / "local.txt").read_text(encoding="utf-8-sig") == "mine"


def test_late_tree_is_never_overwritten_and_cancel_is_not_success(home, git_http, tmp_path, capsys,
                                                                   monkeypatch):
    from hermes_cli import plugins_cmd_install

    first, late = _repo(tmp_path, "first"), _repo(tmp_path, "late")
    first_sha, late_sha = _commit(first, "first", "v1"), _commit(late, "late", "v1")
    real_install = plugins_cmd_install.cmd_install

    def racing_user(identifier, **kwargs):
        name = kwargs.get("expected_name")
        if name == "late":  # a same-named tree appears after the plan was made
            (home / "plugins" / "late").mkdir(parents=True)
            (home / "plugins" / "late" / "mine.txt").write_text("mine", encoding="utf-8")
        if name == "second":
            raise KeyboardInterrupt
        return real_install(identifier, **kwargs)

    monkeypatch.setattr(plugins_cmd_install, "cmd_install", racing_user)
    rc = _restore(tmp_path, [
        {"name": "first", "origin": f"{git_http}/first.git", "revision": first_sha},
        {"name": "late", "origin": f"{git_http}/late.git", "revision": late_sha},
        {"name": "second", "origin": f"{git_http}/second.git", "revision": "c" * 40},
        {"name": "third", "origin": f"{git_http}/third.git", "revision": "d" * 40},
    ])
    out = capsys.readouterr().out
    assert rc == 130
    assert "not installed (or not finished): second, third. Installed: first." in out
    assert (home / "plugins" / "late" / "mine.txt").read_text(encoding="utf-8-sig") == "mine"
    assert sorted(p.name for p in (home / "plugins" / "late").iterdir()) == ["mine.txt"]


def test_subdirectory_install_round_trips_and_its_published_code_vouches_for_the_revision(home, git_http, tmp_path,
                                                                                           capsys):
    from hermes_cli.plugins_cmd_git import _read_install_metadata, _write_install_metadata
    from hermes_cli.plugins_receipts import export_receipts, plan_restore

    work = _repo(tmp_path, "mono")
    (work / "README.md").write_text("outside the leaf\n", encoding="utf-8")
    leaf = work / "pkgs" / "leaf"
    leaf.mkdir(parents=True)
    (leaf / "plugin.yaml").write_text(yaml.safe_dump({"name": "nested", "version": "1.0.0"}), encoding="utf-8")
    (leaf / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
    _git(work, "add", ".")
    _git(work, "commit", "-qm", "v1")
    _git(work, "push", "-q", "origin", "HEAD:main")
    sha = _git(work, "rev-parse", "HEAD")
    receipt = {"name": "nested", "origin": f"{git_http}/mono.git#pkgs/leaf", "revision": sha}
    assert _restore(tmp_path, [receipt]) == 0 and "Installed 1 of 1." in capsys.readouterr().out
    plugins = home / "plugins"
    assert not (plugins / "nested" / ".git").exists()  # only the subdirectory was published

    def actions(doc) -> dict:
        return {s.name: (s.action, s.detail) for s in plan_restore(doc, plugins)}

    exported = export_receipts(plugins, None)
    assert [(p["name"], p["origin"], p["revision"]) for p in exported["plugins"]] == [
        ("nested", receipt["origin"], sha)]
    assert actions(exported)["nested"][0] == "match"  # repeat restore: nothing to install
    (plugins / "nested" / "notes.json").write_text("{}", encoding="utf-8")  # user state is not code
    assert actions(exported)["nested"][0] == "match"
    wrong = {"version": 1, "plugins": [{**receipt, "origin": f"{git_http}/mono.git#pkgs/other"}]}
    assert actions(wrong)["nested"][0] == "conflict"

    # Edited code no longer matches the recorded revision: kept and reported, never a match.
    (plugins / "nested" / "extra.py").write_text("x = 1\n", encoding="utf-8")
    assert actions(exported)["nested"] == ("revision_differs", "same origin; plugin files changed since install: kept")

    # A missing .git is explained only by a subdirectory source: a full-repo row stays drift.
    rows = _read_install_metadata()
    rows["nested"] = {**rows["nested"], "source": f"{git_http}/mono.git"}
    _write_install_metadata(rows)
    assert export_receipts(plugins, None)["plugins"] == []
    assert actions({"version": 1, "plugins": [{**receipt, "origin": f"{git_http}/mono.git"}]})["nested"][0] == "conflict"
