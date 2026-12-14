"""Build and execute an SDK-only artifact, outside the source tree and without site packages."""

from __future__ import annotations

from contextlib import contextmanager
from email.parser import BytesParser
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tarfile
from zipfile import ZipFile

import pytest

from hermes_sdk import ProtocolError, __version__
from hermes_sdk._runner import Channel, LIMIT, VERSION, digest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def dist(tmp_path_factory):
    out = tmp_path_factory.mktemp("sdk-build")
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/build_sdk_wheel.py"),
            "--out-dir",
            str(out),
        ],
        check=True,
        cwd=out,
        timeout=60,
    )
    (wheel,) = out.glob("*.whl")
    (sdist,) = out.glob("*.tar.gz")
    return wheel, sdist


def test_distributions_are_self_contained(dist, tmp_path):
    wheel, sdist = dist
    with ZipFile(wheel) as archive:
        members = archive.namelist()
        assert "hermes_sdk/py.typed" in members
        assert all(
            n.startswith("hermes_sdk/") or n.partition("/")[0].endswith(".dist-info")
            for n in members
        )
        metadata = BytesParser().parsebytes(
            archive.read(next(n for n in members if n.endswith("/METADATA")))
        )
        assert metadata["Name"] == "nous-hermes-plugin-sdk"
        assert metadata["Version"] == __version__
        assert metadata["Requires-Python"] == ">=3.11"
        assert not metadata.get_all("Requires-Dist")
    with tarfile.open(sdist) as source:
        files = {item.name.partition("/")[2] for item in source if item.isfile()}
        assert {"pyproject.toml", "README.md", "hermes_sdk/py.typed"} <= files
        assert {n for n in members if n.startswith("hermes_sdk/")} == {
            n for n in files if n.startswith("hermes_sdk/")
        }
    script = """
import sys
sys.path.insert(0, sys.argv[1])
import hermes_sdk, pkgutil, importlib
for module in pkgutil.walk_packages(hermes_sdk.__path__, 'hermes_sdk.'):
    importlib.import_module(module.name)
from hermes_sdk.testing import TestHost
from hermes_sdk._runner import audit
p = hermes_sdk.Plugin('demo')
@p.tool
def double(n: int) -> int:
    return n * 2
print(TestHost(p).invoke_tool('double', n=21), audit()['core'], audit()['packages'])
"""
    for interpreter in {sys.executable, shutil.which("python3.11") or sys.executable}:
        run = subprocess.run(
            [interpreter, "-ISB", "-c", script, str(wheel)],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert run.stdout.strip() == "42 [] ['nous-hermes-plugin-sdk']"


@pytest.mark.parametrize(
    "raw", [b"[]", b"{}{}", b'{"v":NaN}', b'{"v":1e999}', b'{"v":1,"v":2}', b"\xff"]
)
def test_channel_rejects_non_json_objects(raw):
    one, two = socket.socketpair()
    with Channel(one) as ch, two:
        two.sendall(raw + b"\n")
        with pytest.raises(ProtocolError):
            ch.recv()


def test_channel_bounds_and_eof():
    one, two = socket.socketpair()
    with Channel(one) as ch, two:
        with pytest.raises(ProtocolError):
            ch.send({"v": "x" * LIMIT})
        with pytest.raises(ProtocolError):
            ch.send({"v": float("inf")})
        two.sendall(b"{}")
        two.shutdown(socket.SHUT_WR)
        with pytest.raises(ProtocolError):
            ch.recv()
        with pytest.raises(EOFError):
            ch.recv()
    assert one.fileno() == -1


_PLUGIN = """
from hermes_sdk import Plugin, current
from .helper import prefix
app = Plugin('demo')
@app.tool
async def record(text: str):
    service = current()
    greeting = service.setting('prefix', prefix)
    service.set_setting('last', text)
    count = service.read_state('count', 0)
    service.write_state('count', count + 1)
    return greeting + text
@app.tool
def fail():
    raise RuntimeError('private details')
def register(ctx):
    app.register(ctx)
    ctx.register_hook('echo', lambda **kwargs: kwargs['text'], hold_stream=False)
"""


@contextmanager
def worker(wheel, base, *, core=False):
    root = base / "demo"
    root.mkdir()
    (root / "__init__.py").write_text(_PLUGIN, encoding="utf-8")
    (root / "helper.py").write_text("prefix = 'hello '", encoding="utf-8")
    hello = dict(plugin="demo", version=VERSION, root=str(root), digest=digest(root))
    launch = "import sys,runpy; sys.path.insert(0, sys.argv.pop(1)); "
    if core:
        launch += "sys.modules['agent'] = None; "
    launch += "runpy.run_module('hermes_sdk._runner',run_name='__main__')"
    parent, child = socket.socketpair()
    with Channel(parent) as ch, child:
        parent.settimeout(8)
        fd = child.fileno()
        proc = subprocess.Popen(
            [sys.executable, "-ISB", "-c", launch, str(wheel), str(fd)],
            pass_fds=(fd,),
            cwd=base,
            stdin=subprocess.DEVNULL,
        )
        child.close()
        try:
            yield ch, hello
            assert proc.wait(timeout=8) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)


@pytest.mark.skipif(os.name == "nt", reason="requires POSIX pass_fds")
def test_real_worker_services_errors_and_close(dist, tmp_path):
    with worker(dist[0], tmp_path) as (ch, hello):
        ch.send(hello)
        ready = ch.recv()
        assert ready["type"] == "ready" and ready["digest"] == hello["digest"]
        assert ready["audit"]["core"] == []
        assert [d["name"] for d in ready["items"]] == ["record", "fail", "echo"]
        ch.send(dict(type="call", id=1, index=0, payload={"args": {"text": "you"}}))
        for op, key, value, reply in [
            ("setting", "prefix", "hello ", "hi "),
            ("set_setting", "last", "you", None),
            ("read_state", "count", 0, 3),
            ("write_state", "count", 4, None),
        ]:
            assert ch.recv() == dict(type="service", id=1, op=op, key=key, value=value)
            ch.send(dict(type="value", id=1, value=reply))
        assert ch.recv()["value"] == "hi you"
        ch.send(dict(type="call", id=2, index=1, payload={"args": {}}))
        error = ch.recv()
        assert error["type"] == "error" and error["reason"] == "RuntimeError"
        assert "private details" not in json.dumps(error)
        ch.send(dict(type="call", id=3, index=2, payload={"text": "still running"}))
        assert ch.recv()["value"] == "still running"
        ch.send(dict(type="call", id=4, index=-1, payload={"text": "not a hook"}))
        assert ch.recv()["category"] == "protocol"
        ch.send({"type": "close"})
        assert ch.recv()["type"] == "closed"


@pytest.mark.skipif(os.name == "nt", reason="requires POSIX pass_fds")
@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("version", "protocol mismatch"),
        ("artifact", "artifact changed"),
        ("core", "core is visible in child"),
    ],
)
def test_handshake_refuses_bad_environment(dist, tmp_path, change, reason):
    with worker(dist[0], tmp_path, core=change == "core") as (ch, hello):
        if change == "version":
            hello["version"] = True
        elif change == "artifact":
            (Path(hello["root"]) / "helper.py").write_text(
                "prefix = 'new'", encoding="utf-8"
            )
        ch.send(hello)
        frame = ch.recv()
        assert frame["type"] == "refused" and frame["reason"] == reason


@pytest.mark.skipif(os.name == "nt", reason="requires POSIX pass_fds")
def test_service_reply_must_belong_to_the_active_call(dist, tmp_path):
    with worker(dist[0], tmp_path) as (ch, hello):
        ch.send(hello)
        assert ch.recv()["type"] == "ready"
        ch.send(dict(type="call", id=1, index=0, payload={"args": {"text": "you"}}))
        assert ch.recv()["op"] == "setting"
        ch.send(dict(type="value", id=True, value="wrong call"))
        error = ch.recv()
        assert error["id"] == 1 and error["category"] == "protocol"
        ch.send({"type": "close"})
        assert ch.recv()["type"] == "closed"


def test_digest_ignores_cache_but_not_relative_names(tmp_path):
    package = tmp_path / "plugin"
    package.mkdir()
    source = package / "first.py"
    source.write_text("x = 1", encoding="utf-8")
    first = digest(package)
    cache = package / "__pycache__"
    cache.mkdir()
    (cache / "file.pyc").write_bytes(b"ignored")
    assert digest(package) == first
    source.rename(package / "second.py")
    assert digest(package) != first
