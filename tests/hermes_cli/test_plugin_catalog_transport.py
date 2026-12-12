from io import BytesIO
import subprocess
import tarfile

import httpx
from httpx import Client
import pytest

from hermes_cli import plugin_catalog_transport as transport
from hermes_cli import plugins_cmd as pc


SHA = "a" * 40
URL = "https://github.com/example/demo.git"


def _pack(path="repo/plugins/demo/plugin.yaml", sha=SHA, kind=tarfile.REGTYPE):
    stream = BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz", pax_headers={"comment": sha}) as archive:
        info = tarfile.TarInfo(path)
        info.type = kind
        info.size = 4 if kind == tarfile.REGTYPE else 0
        archive.addfile(info, BytesIO(b"demo"))
    return stream.getvalue()


def _mock(monkeypatch, handler):
    client = Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(transport.httpx, "Client", lambda **options: client)


def test_clone_timeout_then_api_redirect(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_PLUGIN_TRANSPORT", "auto")
    hosts = []

    def clone(path, url, sha, subdir):
        assert (url, sha, subdir) == (URL, SHA, "plugins/demo")
        path.mkdir()
        (path / "partial").touch()
        raise pc.PluginOperationError("timeout", failure_class="clone_failed") from subprocess.TimeoutExpired("git", 300)

    def respond(request):
        hosts.append(request.url.host)
        assert "authorization" not in request.headers
        assert request.url.path.endswith("/" + SHA)
        if len(hosts) == 1:
            return httpx.Response(503)
        if len(hosts) == 2:
            return httpx.Response(302, headers={"location": f"https://codeload.github.com/example/demo/legacy.tar.gz/{SHA}"})
        return httpx.Response(200, stream=httpx.ByteStream(_pack()))

    monkeypatch.setattr(pc, "_clone_plugin_repo", clone)
    _mock(monkeypatch, respond)
    staged = tmp_path / "plugin"
    assert transport.stage_catalog_pin(staged, URL, SHA, "plugins/demo") == SHA
    assert hosts == ["codeload.github.com", "api.github.com", "codeload.github.com"]
    assert not (staged / "partial").exists()
    assert (staged / "plugins/demo/plugin.yaml").read_bytes() == b"demo"


@pytest.mark.parametrize("payload", [
    _pack(sha="b" * 40), _pack(path="repo/../escape"), _pack(path="/abs"),
    _pack(path="repo/.git/config"), _pack(kind=tarfile.SYMTYPE), _pack(kind=tarfile.LNKTYPE),
    _pack(kind=tarfile.FIFOTYPE), _pack()[:-9], b"not gzip",
])
def test_bad_archive_fails_closed(tmp_path, monkeypatch, payload):
    monkeypatch.setenv("HERMES_PLUGIN_TRANSPORT", "archive")
    monkeypatch.setattr(pc, "_clone_plugin_repo", lambda *args: pytest.fail("unexpected Git"))
    _mock(monkeypatch, lambda request: httpx.Response(200, stream=httpx.ByteStream(payload)))
    with pytest.raises(pc.PluginOperationError, match="archive update failed"):
        transport.stage_catalog_pin(tmp_path / "staged", URL, SHA, None)
    assert not (tmp_path / "escape").exists()


@pytest.mark.parametrize("url,sha,mode,reason", [
    (URL, SHA, "git", "connection reset"), (URL, SHA, "auto", "authentication failed"),
    (URL, SHA, "auto", "revision mismatch"), (URL, "main", "auto", "connection reset"),
    ("https://github.com.example.org/org/demo", SHA, "auto", "connection reset"),
    ("ssh://github.com/org/demo", SHA, "auto", "connection reset"),
])
def test_no_downgrade(tmp_path, monkeypatch, url, sha, mode, reason):
    def refuse(*args):
        raise pc.PluginOperationError(reason, failure_class="clone_failed")

    monkeypatch.setenv("HERMES_PLUGIN_TRANSPORT", mode)
    monkeypatch.setattr(pc, "_clone_plugin_repo", refuse)
    monkeypatch.setattr(transport, "_archive", lambda *args: pytest.fail("unexpected archive"))
    with pytest.raises(pc.PluginOperationError, match=reason):
        transport.stage_catalog_pin(tmp_path / "staged", url, sha, None)


def test_archive_only_limits_and_redirects(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_PLUGIN_TRANSPORT", "archive")
    _mock(monkeypatch, lambda request: httpx.Response(302, headers={"location": "https://example.org/file"}))
    with pytest.raises(pc.PluginOperationError, match="redirect"):
        transport.stage_catalog_pin(tmp_path / "redirect", URL, SHA, None)
    monkeypatch.setattr(transport, "_PACKED", 2)
    _mock(monkeypatch, lambda request: httpx.Response(200, stream=httpx.ByteStream(_pack())))
    with pytest.raises(pc.PluginOperationError, match="exceeds limit"):
        transport.stage_catalog_pin(tmp_path / "limit", URL, SHA, None)


def test_git_success_skips_http(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_PLUGIN_TRANSPORT", "auto")
    monkeypatch.setattr(pc, "_clone_plugin_repo", lambda *args: SHA)
    monkeypatch.setattr(transport, "_archive", lambda *args: pytest.fail("unexpected archive"))
    assert transport.stage_catalog_pin(tmp_path / "staged", URL, SHA, None) == SHA


def test_catalog_install_without_git_metadata(tmp_path, monkeypatch):
    from hermes_cli.plugins_cmd_install import _clone_at_reviewed_commit

    monkeypatch.setenv("HERMES_PLUGIN_TRANSPORT", "archive")
    monkeypatch.setattr(pc, "_clone_plugin_repo", lambda *args: pytest.fail("unexpected Git"))
    monkeypatch.setattr(pc, "_git_resolve_commit", lambda *args: pytest.fail("no checkout"))
    _mock(monkeypatch, lambda request: httpx.Response(200, stream=httpx.ByteStream(_pack())))
    staged = tmp_path / "staged"
    assert _clone_at_reviewed_commit(staged, URL, SHA, SHA, "plugins/demo", catalog_pin=True) == SHA
    assert (staged / "plugins/demo/plugin.yaml").read_bytes() == b"demo"
