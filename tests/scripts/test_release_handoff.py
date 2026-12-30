"""Release handoffs use exact R2 bytes without advancing a channel."""
import copy
import json
from urllib.parse import unquote

import pytest

from scripts.releases import handoff, r2
from tests.scripts.test_release_r2 import r2_server


@pytest.mark.parametrize('tag', ['v1.2.3', 'canary.20260908T232538Z-v1.2.3', 'rc.1-v1.2.3',
                                 'commit.20260908T232538Z-v1.2.3', None])
def test_stage_and_fetch_bind_tag_commit_and_files_without_feed_writes(tmp_path, monkeypatch, r2_server, tag):
    commit = "a" * 40
    identity = ['--tag', tag, '--commit', commit] if tag else ['--commit-build', commit]
    prefix = f'releases/tag/{tag}/' if tag else f'releases/commit/{commit}/'
    monkeypatch.setenv('GITHUB_SHA', 'c' * 40)
    root = tmp_path / "built"
    root.mkdir()
    data = b"multi-chunk package transport fixture\n" * 90000
    (root / "app.msix").write_bytes(data)
    (root / "Store-app.msix").write_bytes(b"store transport fixture")
    (root / "metadata-windows-x64.json").write_text("{}", encoding="utf-8")
    nested = root / "apt" / "pool build" / "InRelease"
    nested.parent.mkdir(parents=True)
    nested.write_bytes(b"APT index transport fixture")
    handoff.main(["stage", *identity, "--name", "win32-x64",
                  "--root", str(root), "--include", "*.msix", "--include", "metadata-*.json", "--include", "apt/**/*"])
    receipt_key = prefix + 'handoff-win32-x64.json'
    receipt = json.loads(r2_server.store[receipt_key][0])
    assert receipt['schema'] == (1 if tag else 2) and receipt['commit'] == commit
    assert receipt['tag'] == tag if tag else 'tag' not in receipt
    assert {row["path"] for row in receipt["files"]} == {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    assert all(key.startswith(prefix) for key in r2_server.store)
    puts = [path for method, path, _ in r2_server.requests if method == "PUT"]
    assert unquote(puts[-1]).endswith(receipt_key)
    # Nothing is published yet, so only the receipt (the commit point) is conditional.
    receipt_puts = [headers for method, path, headers in r2_server.requests
                    if method == "PUT" and unquote(path).endswith(receipt_key)]
    assert [headers.get("If-None-Match") for headers in receipt_puts] == ["*"]

    downloaded = tmp_path / "downloaded"
    handoff.main(["fetch", *identity, "--name", "win32-x64",
                  "--root", str(downloaded), "--include", "*.msix"])
    assert (downloaded / "app.msix").read_bytes() == data
    assert (downloaded / "Store-app.msix").read_bytes() == b"store transport fixture"
    assert not (downloaded / "metadata-windows-x64.json").exists()
    handoff.main(['stage', *identity, *([] if tag else ['--commit', commit]), '--name', 'win32-x64',
                  '--root', str(root), '--include', '*.msix', '--include', 'metadata-*.json', '--include', 'apt/**/*'])
    handoff.main(['fetch', *identity, '--name', 'win32-x64', '--root', str(downloaded), '--include', 'apt/*'])
    assert (downloaded / nested.relative_to(root)).read_bytes() == nested.read_bytes()

    fetch = lambda target: handoff.main(['fetch', *identity, '--name', 'win32-x64', '--root', str(target)])
    for changed in ({'schema': 2 if tag else 1}, {'commit': 'b' * 40}, {'tag': 'v9.9.9'}, {'name': 'wrong'}):
        r2_server.store[receipt_key] = (json.dumps({**receipt, **changed}).encode(), '"e"')
        with pytest.raises(ValueError, match='identity') as error:
            fetch(tmp_path / 'wrong')
        assert not isinstance(error.value, handoff.MissingReceipt)

    for bad_path in ("../outside", "C:/outside", "dir\\outside", "a//b", "./a", "a%2fb", "a:b", "a?b", "a#b", '', '/abs.msix', 'NUL'):
        bad = copy.deepcopy(receipt)
        bad["files"][0]["path"] = bad_path
        r2_server.store[receipt_key] = (json.dumps(bad).encode(), '"e"')
        r2_server.requests.clear()
        with pytest.raises(ValueError, match="path"):
            fetch(tmp_path / 'unsafe')
        assert len(r2_server.requests) == 1
    bad = copy.deepcopy(receipt)
    bad['files'] += [{**bad['files'][0], 'path': bad['files'][0]['path'].upper()}]
    r2_server.store[receipt_key] = (json.dumps(bad).encode(), '"e"')
    with pytest.raises(ValueError, match='Duplicate'):
        fetch(tmp_path / 'duplicate')
    r2_server.store[receipt_key] = (json.dumps(receipt).encode(), '"e"')
    r2_server.store[prefix + 'app.msix'] = (b"different bytes", '"e"')
    with pytest.raises(ValueError, match="checksum mismatch"):
        fetch(downloaded)
    assert (downloaded / "app.msix").read_bytes() == data


@pytest.mark.parametrize('commit_only', [False, True])
def test_failed_stage_never_publishes_a_receipt_or_channel(tmp_path, r2_server, commit_only):
    tag, commit = "v1.2.3", "a" * 40
    (tmp_path / "one.msix").write_bytes(b"first")
    (tmp_path / "two.msix").write_bytes(b"second")
    prefix = f'releases/commit/{commit}/' if commit_only else f'releases/tag/{tag}/'
    identity = ['--commit-build', commit] if commit_only else ['--tag', tag, '--commit', commit]
    r2_server.fail_put = prefix + 'two.msix'
    with pytest.raises(r2.R2RequestError):
        handoff.main(['stage', *identity, '--name', 'win32-x64', '--root', str(tmp_path), '--include', '*.msix'])
    assert set(r2_server.store) == {prefix + 'one.msix'}
    r2_server.requests.clear()
    with pytest.raises(ValueError, match="No files"):
        handoff.stage(tag, commit, "win32-x64", tmp_path, ["*.zip"])
    assert r2_server.requests == []
    with pytest.raises(ValueError, match="identity"):
        handoff.stage("../bad", commit, "win32-x64", tmp_path, ["*.msix"])
    assert r2_server.requests == []


@pytest.mark.parametrize("commit_only", [False, True])
def test_shared_receipt_files_download_once_and_conflicts_leave_targets_intact(tmp_path, r2_server, commit_only):
    from scripts.releases import handoff

    commit, tag = "a" * 40, "v1.2.3"
    artifact = tmp_path / "shared.bin"
    artifact.write_bytes(b"same shared bytes")
    if commit_only:
        stage = lambda name: handoff.stage_commit_build(commit, name, tmp_path, ["*.bin"])
        fetch = lambda target: handoff.fetch_commit_build(commit, ["one", "two"], target)
        prefix = r2.commit_prefix_for(commit)
    else:
        stage = lambda name: handoff.stage(tag, commit, name, tmp_path, ["*.bin"])
        fetch = lambda target: handoff.fetch(tag, commit, ["one", "two"], target)
        prefix = r2.staging_key_for(tag, "")
    stage("one")
    stage("two")
    r2_server.requests.clear()
    target = tmp_path / "download"
    fetch(target)
    assert (target / "shared.bin").read_bytes() == artifact.read_bytes()
    gets = [url for method, url, _ in r2_server.requests if method == "GET"]
    assert sum(url.endswith(prefix + "shared.bin") for url in gets) == 1

    receipt_key = prefix + "handoff-two.json"
    receipt = json.loads(r2_server.store[receipt_key][0])
    receipt["files"][0]["sha256"] = "0" * 64
    r2_server.store[receipt_key] = (json.dumps(receipt).encode(), '"changed"')
    before = {file.name: file.read_bytes() for file in target.iterdir()}
    with pytest.raises(ValueError, match="Conflicting"):
        fetch(target)
    assert {file.name: file.read_bytes() for file in target.iterdir()} == before


def test_commit_identity_and_simultaneous_namespaces(tmp_path, r2_server):
    commit = 'a' * 40
    for bad in ('abc', commit[:39], 'g' * 40, '', None, ' ' * 40):
        with pytest.raises(ValueError):
            handoff.validate_commit_identity(bad, 'win32-x64')
    with pytest.raises(ValueError):
        handoff.validate_commit_identity(commit, 'Bad Name')
    (tmp_path / 'app.msix').write_bytes(b'commit bytes')
    args = ['stage', '--commit-build', commit, '--name', 'win32-x64', '--root', str(tmp_path), '--include', '*.msix']
    for conflict in (['--commit', 'b' * 40], ['--tag', 'v1.2.3']):
        with pytest.raises(SystemExit):
            handoff.main([*args, *conflict])
    assert r2_server.requests == []
    handoff.main(args)
    (tmp_path / 'app.msix').write_bytes(b'tag bytes')
    handoff.stage('v1.2.3', commit, 'win32-x64', tmp_path, ['*.msix'])
    for identity, data in ((['--commit-build', commit], b'commit bytes'),
                           (['--tag', 'v1.2.3', '--commit', commit], b'tag bytes')):
        handoff.main(['fetch', *identity, '--name', 'win32-x64', '--root', str(tmp_path / 'out')])
        assert (tmp_path / 'out/app.msix').read_bytes() == data
    with pytest.raises(handoff.MissingReceipt):
        handoff.read_commit_receipt('b' * 40, 'win32-x64')
    r2_server.store[f'releases/commit/{commit}/handoff-win32-x64.json'] = (b'not-json', '"e"')
    with pytest.raises(json.JSONDecodeError):
        handoff.read_commit_receipt(commit, 'win32-x64')


@pytest.mark.parametrize('tag', ['v1.2.3', None])
def test_public_handoff_downloads_exact_staged_bytes_without_credentials(tmp_path, monkeypatch, r2_server, tag):
    import os
    from pathlib import Path
    import subprocess
    import sys

    commit = 'a' * 40
    identity = ['--tag', tag, '--commit', commit] if tag else ['--commit-build', commit]
    prefix = f'releases/tag/{tag}/' if tag else f'releases/commit/{commit}/'
    built = tmp_path / 'built'
    built.mkdir()
    payload = b'public artifact transport fixture\n' * 90000
    (built / 'app x64.msix').write_bytes(payload)
    handoff.main(['stage', *identity, '--name', 'win32-x64', '--root', str(built), '--include', '*.msix'])
    for key in ('CLOUDFLARE_R2_ACCOUNT_ID', 'CLOUDFLARE_R2_ACCESS_KEY_ID',
                'CLOUDFLARE_R2_SECRET_ACCESS_KEY', 'CLOUDFLARE_R2_BUCKET'):
        monkeypatch.delenv(key)
    r2_server.requests.clear()
    download = tmp_path / 'downloaded'
    base = f'http://127.0.0.1:{r2_server.server_port}/hermes-releases'
    args = ['fetch', *identity, '--public-base', base, '--name', 'win32-x64',
            '--root', str(download), '--include', '*.msix']
    handoff.main(args)
    assert (download / 'app x64.msix').read_bytes() == payload
    receipt_file = download / 'handoff-win32-x64.json'
    original_receipt = receipt_file.read_bytes()
    assert json.loads(original_receipt)['commit'] == commit
    assert all(method == 'GET' and not any(k.lower() == 'authorization' for k in headers)
               for method, _, headers in r2_server.requests)
    assert any(path.endswith('/app%20x64.msix') for _, path, _ in r2_server.requests)
    result = subprocess.run([sys.executable, '-m', 'scripts.releases.handoff', *args],
                            cwd=Path(__file__).resolve().parents[2], env=os.environ,
                            capture_output=True, text=True, encoding='utf-8', timeout=30, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (download / 'app x64.msix').read_bytes() == payload
    # A bad CDN object cannot replace a previously verified local download.
    r2_server.store[prefix + 'app x64.msix'] = (b'corrupt', '"changed"')
    with pytest.raises(ValueError, match='checksum mismatch'):
        handoff.main(args)
    assert (download / 'app x64.msix').read_bytes() == payload
    assert receipt_file.read_bytes() == original_receipt
    assert sorted(p.name for p in download.iterdir()) == ['app x64.msix', receipt_file.name]
    bad = json.loads(original_receipt)
    bad['commit'] = 'b' * 40
    r2_server.store[prefix + receipt_file.name] = (json.dumps(bad).encode(), '"bad"')
    r2_server.requests.clear()
    with pytest.raises(ValueError, match='identity'):
        handoff.main(args)
    assert len(r2_server.requests) == 1
    bad = json.loads(original_receipt)
    bad['files'][0]['path'] = '../outside.msix'
    r2_server.store[prefix + receipt_file.name] = (json.dumps(bad).encode(), '"bad"')
    r2_server.requests.clear()
    with pytest.raises(ValueError, match='path'):
        handoff.main(args)
    assert len(r2_server.requests) == 1
    assert not (tmp_path / 'outside.msix').exists()


def test_public_handoff_rejects_unsafe_origins_paths_and_redirects(tmp_path, r2_server):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    commit = 'a' * 40
    args = ['fetch', '--commit-build', commit, '--name', 'win32-x64', '--root', str(tmp_path / 'out')]
    for base in ('http://cdn.example', 'https://user:password@cdn.example', 'file:///tmp',
                 'https://cdn.example/?token=private', 'https://cdn.example/#fragment',
                 'https://cdn.example/../escape', 'https://cdn.example/%2e%2e/escape'):
        with pytest.raises(ValueError, match='public'):
            handoff.main([*args, '--public-base', base])
    assert r2_server.requests == []

    class Redirect(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302)
            self.send_header('Location', f'http://127.0.0.1:{r2_server.server_port}/hermes-releases/unwanted')
            self.send_header('Content-Length', '0')
            self.end_headers()

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Redirect)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with pytest.raises(r2.R2RequestError) as error:
            handoff.main([*args, '--public-base', f'http://127.0.0.1:{server.server_port}'])
        assert error.value.status == 302
        assert r2_server.requests == []
        assert not (tmp_path / 'out').exists()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_a_commit_claim_stages_under_its_claim_despite_its_commit_identity_env(tmp_path, monkeypatch):
    # A commit claim's legs export HERMES_BUILD_COMMIT (the Commit<sha7> identity) beside the claim
    # tag; the handoff CLI must stage under the claim archive, never fall into tagless commit mode.
    commit, tag = "a" * 40, "commit.20261026T180000Z-v1.2.3"
    monkeypatch.setenv("HERMES_BUILD_COMMIT", commit)
    calls = []
    monkeypatch.setattr(handoff, "stage", lambda *args, **_options: calls.append(("tag", *args)))
    monkeypatch.setattr(handoff, "stage_commit_build", lambda *args: calls.append(("commit", *args)))
    handoff.main(["stage", "--tag", tag, "--commit", commit, "--name", "win32-x64",
                  "--root", str(tmp_path), "--include", "*.msix"])
    assert calls == [("tag", tag, commit, "win32-x64", tmp_path, ["*.msix"])]


def test_fetch_downloads_multiple_receipt_files_concurrently(tmp_path, monkeypatch, request, capsys):
    import os
    import threading
    from scripts.releases import r2_multipart
    from tests.scripts.test_release_r2 import _R2StubHandler

    server = request.getfixturevalue("r2_server")
    commit, tag = "a" * 40, "v1.2.3"
    built = tmp_path / "built"
    built.mkdir()
    one = os.urandom(3 * 1024 + 97)
    two = os.urandom(3 * 1024 + 131)
    (built / "one.msix").write_bytes(one)
    (built / "two.msix").write_bytes(two)
    handoff.stage(tag, commit, "win32-x64", built, ["*.msix"])
    server.requests.clear()

    monkeypatch.setattr(r2_multipart, "DOWNLOAD_PART_SIZE", 1024)
    both_started = threading.Barrier(2, timeout=3.0)
    original_get = _R2StubHandler.do_GET

    def barrier_on_chunk0(handler):
        if handler.headers.get("Range") == "bytes=0-1023" and handler.path.endswith(("/one.msix", "/two.msix")):
            both_started.wait()
        original_get(handler)

    monkeypatch.setattr(_R2StubHandler, "do_GET", barrier_on_chunk0)
    capsys.readouterr()
    dest = tmp_path / "downloaded"
    handoff.fetch(tag, commit, ["win32-x64"], dest, ["*.msix"])
    assert (dest / "one.msix").read_bytes() == one
    assert (dest / "two.msix").read_bytes() == two
    assert (dest / "handoff-win32-x64.json").is_file()
    err = capsys.readouterr().err
    assert "Downloaded 2 receipt-bound files" in err
    assert "one.msix" in err and "two.msix" in err


def test_fetch_partial_failure_cancels_queued_siblings_and_cleans_temps(tmp_path, monkeypatch, request):
    import contextlib
    import os
    import threading
    from scripts.releases import r2_multipart
    from tests.scripts.test_release_r2 import _R2StubHandler

    server = request.getfixturevalue("r2_server")
    commit, tag = "a" * 40, "v1.2.3"
    built = tmp_path / "built"
    built.mkdir()
    large = os.urandom(4 * 1024)
    small = b"small failing package"
    (built / "a-queued.msix").write_bytes(large)
    (built / "b-failing.msix").write_bytes(small)
    handoff.stage(tag, commit, "win32-x64", built, ["*.msix"])
    server.requests.clear()

    dest = tmp_path / "downloaded"
    dest.mkdir()
    (dest / "b-failing.msix").write_bytes(b"prior verified bytes")
    (dest / "handoff-win32-x64.json").write_bytes(b"prior receipt")

    pool = r2_multipart._RangedSlotPool(1)
    monkeypatch.setattr(r2_multipart, "DOWNLOAD_PART_SIZE", 1024)
    monkeypatch.setattr(r2_multipart, "_RANGED_SLOTS", pool)
    monkeypatch.setattr(r2, "_wait_for_retry", lambda _delay, events: not any(e.is_set() for e in events))

    part_queued = threading.Event()
    real_wait = pool._cond.wait

    def track_wait(timeout=None):
        part_queued.set()
        return real_wait(timeout)

    monkeypatch.setattr(pool._cond, "wait", track_wait)
    original_get = _R2StubHandler.do_GET
    requested_large: list[str] = []

    def coordinated_get(handler):
        if handler.path.endswith("/a-queued.msix"):
            requested_large.append(handler.headers.get("Range") or "")
            original_get(handler)
            return
        if handler.path.endswith("/b-failing.msix"):
            assert part_queued.wait(timeout=5.0)
            handler._send(404, b"NoSuchKey")
            return
        original_get(handler)

    monkeypatch.setattr(_R2StubHandler, "do_GET", coordinated_get)
    outcome: list[BaseException] = []

    def run_fetch():
        try:
            handoff.fetch(tag, commit, ["win32-x64"], dest, ["*.msix"])
        except BaseException as exc:
            outcome.append(exc)

    worker = threading.Thread(target=run_fetch, daemon=True)
    with contextlib.ExitStack() as other_transfer:
        other_transfer.enter_context(pool.slot())
        worker.start()
        worker.join(timeout=5.0)
        finished_while_held = not worker.is_alive()
    worker.join(timeout=5.0)

    assert finished_while_held, "queued sibling kept waiting after batch failure"
    assert len(outcome) == 1 and isinstance(outcome[0], r2.R2RequestError) and outcome[0].status == 404
    assert requested_large == []
    assert not (dest / "a-queued.msix").exists()
    assert (dest / "b-failing.msix").read_bytes() == b"prior verified bytes"
    assert (dest / "handoff-win32-x64.json").read_bytes() == b"prior receipt"
    assert sorted(p.name for p in dest.iterdir()) == ["b-failing.msix", "handoff-win32-x64.json"]


def test_fetch_rejects_sha256_mismatch_in_concurrent_batch_without_writing_receipts(tmp_path, monkeypatch, request):
    import os
    from scripts.releases import r2_multipart

    server = request.getfixturevalue("r2_server")
    commit, tag = "a" * 40, "v1.2.3"
    built = tmp_path / "built"
    built.mkdir()
    good = os.urandom(3 * 1024 + 55)
    corrupt_orig = os.urandom(3 * 1024 + 77)
    (built / "good.msix").write_bytes(good)
    (built / "corrupt.msix").write_bytes(corrupt_orig)
    handoff.stage(tag, commit, "win32-x64", built, ["*.msix"])

    prefix = f"releases/tag/{tag}/"
    corrupt_bytes = corrupt_orig[:-1] + bytes([corrupt_orig[-1] ^ 0xFF])
    server.store[prefix + "corrupt.msix"] = (corrupt_bytes, '"bad"')
    monkeypatch.setattr(r2_multipart, "DOWNLOAD_PART_SIZE", 1024)
    monkeypatch.setattr(r2, "_wait_for_retry", lambda _delay, events: not any(e.is_set() for e in events))

    dest = tmp_path / "downloaded"
    dest.mkdir()
    (dest / "corrupt.msix").write_bytes(b"keep prior corrupt target")
    with pytest.raises(ValueError, match="checksum mismatch"):
        handoff.fetch(tag, commit, ["win32-x64"], dest, ["*.msix"])

    assert (dest / "corrupt.msix").read_bytes() == b"keep prior corrupt target"
    assert not (dest / "handoff-win32-x64.json").exists()
    assert not [p for p in dest.iterdir() if p.name.startswith(".")]


def test_fetch_propagates_outer_time_budget_to_concurrent_file_workers(tmp_path, monkeypatch, request):
    import time
    from tests.scripts.test_release_r2 import _stalling_tcp_server, _trickle

    request.getfixturevalue("r2_server")
    commit, tag = "a" * 40, "v1.2.3"
    built = tmp_path / "built"
    built.mkdir()
    (built / "fast.msix").write_bytes(b"fast bytes")
    (built / "slow.msix").write_bytes(b"x" * 2048)
    handoff.stage(tag, commit, "win32-x64", built, ["*.msix"])

    port, _accepted, close = _stalling_tcp_server(
        _trickle(b"HTTP/1.1 200 OK\r\nContent-Length: 2048\r\n\r\n", seconds=10.0)
    )
    real_connection = r2._connection

    def slow_for_second(url, timeout):
        if url.endswith("/slow.msix"):
            return real_connection(f"http://127.0.0.1:{port}/hermes-releases/releases/tag/{tag}/slow.msix", timeout)
        return real_connection(url, timeout)

    monkeypatch.setattr(r2, "_connection", slow_for_second)
    monkeypatch.setattr(r2, "_wait_for_retry", lambda _delay, events: not any(e.is_set() for e in events))
    dest = tmp_path / "downloaded"
    try:
        started = time.monotonic()
        with pytest.raises(TimeoutError), r2.time_budget(0.5):
            handoff.fetch(tag, commit, ["win32-x64"], dest, ["*.msix"])
        assert time.monotonic() - started < 5.0
        assert not (dest / "slow.msix").exists()
        assert not (dest / "handoff-win32-x64.json").exists()
        assert not [p for p in dest.iterdir() if p.name.startswith(".")]
    finally:
        close()


@pytest.mark.parametrize("phase", ["headers", "body", "silent"])
def test_fetch_cancels_unbudgeted_trickling_single_stream_sibling_on_failure(tmp_path, monkeypatch, request, phase):
    import threading
    import time
    from tests.scripts.test_release_r2 import _R2StubHandler, _stalling_tcp_server

    request.getfixturevalue("r2_server")
    commit, tag = "a" * 40, "v1.2.3"
    built = tmp_path / "built"
    built.mkdir()
    (built / "a-trickle.msix").write_bytes(b"x" * 100)
    (built / "b-fatal.msix").write_bytes(b"fatal package")
    handoff.stage(tag, commit, "win32-x64", built, ["*.msix"])

    trickling = threading.Event()

    def trickle_sibling(conn, release):
        req = b""
        while b"\r\n\r\n" not in req:
            chunk = conn.recv(4096)
            if not chunk:
                return
            req += chunk
        trickling.set()
        if phase == "silent":
            release.wait(timeout=10.0)
            return
        if phase == "headers":
            stream = b"HTTP/1.1 200 OK\r\nX-Pad: " + b"a" * 80 + b"\r\nContent-Length: 100\r\n\r\n" + b"x" * 100
        else:
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n")
            stream = b"x" * 100
        for idx in range(len(stream)):
            if release.wait(0.05):
                return
            try:
                conn.sendall(stream[idx:idx + 1])
            except OSError:
                return

    port, _accepted, close = _stalling_tcp_server(trickle_sibling)
    real_connection = r2._connection
    original_get = _R2StubHandler.do_GET

    def route_trickle(url, timeout):
        if url.endswith("/a-trickle.msix"):
            return real_connection(
                f"http://127.0.0.1:{port}/hermes-releases/releases/tag/{tag}/a-trickle.msix",
                timeout,
            )
        return real_connection(url, timeout)

    def fail_after_trickle_starts(handler):
        if handler.path.endswith("/b-fatal.msix"):
            assert trickling.wait(timeout=5.0)
            handler._send(404, b"NoSuchKey")
            return
        original_get(handler)

    monkeypatch.setattr(r2, "_connection", route_trickle)
    monkeypatch.setattr(_R2StubHandler, "do_GET", fail_after_trickle_starts)
    dest = tmp_path / "downloaded"
    try:
        started = time.monotonic()
        with pytest.raises(r2.R2RequestError) as raised:
            handoff.fetch(tag, commit, ["win32-x64"], dest, ["*.msix"])
        elapsed = time.monotonic() - started
        assert raised.value.status == 404
        assert elapsed < 3.0, f"unbudgeted {phase} trickle blocked batch cancellation for {elapsed:.2f}s"
        assert not (dest / "a-trickle.msix").exists()
        assert not (dest / "handoff-win32-x64.json").exists()
        assert not [p for p in dest.iterdir() if p.name.startswith(".")]
    finally:
        close()


def test_fetch_completes_in_one_request_when_headers_and_body_pause_past_cancel_poll(tmp_path, monkeypatch, request):
    import threading
    from tests.scripts.test_release_r2 import _stalling_tcp_server

    request.getfixturevalue("r2_server")
    commit, tag = "a" * 40, "v1.2.3"
    built = tmp_path / "built"
    built.mkdir()
    body = b"paused-but-healthy-payload" * 40
    (built / "a-paused.msix").write_bytes(body)
    (built / "b-fast.msix").write_bytes(b"fast-sibling")
    handoff.stage(tag, commit, "win32-x64", built, ["*.msix"])

    pause_s = r2._CANCEL_POLL_INTERVAL + 0.15
    hits = [0]
    lock = threading.Lock()

    def pause_then_send(conn, release):
        with lock:
            hits[0] += 1
        req = b""
        while b"\r\n\r\n" not in req:
            chunk = conn.recv(4096)
            if not chunk:
                return
            req += chunk
        # Pause past one cancel poll before headers and again mid-body; must succeed on attempt 1.
        if release.wait(pause_s):
            return
        half = len(body) // 2
        header = f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\n\r\n".encode()
        try:
            conn.sendall(header + body[:half])
            if release.wait(pause_s):
                return
            conn.sendall(body[half:])
        except OSError:
            return

    port, _accepted, close = _stalling_tcp_server(pause_then_send)
    real_connection = r2._connection

    def route_paused(url, timeout):
        if url.endswith("/a-paused.msix"):
            return real_connection(
                f"http://127.0.0.1:{port}/hermes-releases/releases/tag/{tag}/a-paused.msix",
                timeout,
            )
        return real_connection(url, timeout)

    monkeypatch.setattr(r2, "_connection", route_paused)
    dest = tmp_path / "downloaded"
    try:
        handoff.fetch(tag, commit, ["win32-x64"], dest, ["*.msix"])
        assert hits[0] == 1
        assert (dest / "a-paused.msix").read_bytes() == body
        assert (dest / "b-fast.msix").read_bytes() == b"fast-sibling"
        assert (dest / "handoff-win32-x64.json").is_file()
    finally:
        close()


def test_stage_uploads_artifacts_in_parallel_and_writes_receipt_last(tmp_path, monkeypatch):
    import threading

    built = tmp_path / "built"
    built.mkdir()
    (built / "one.msix").write_bytes(b"first-payload")
    (built / "two.msix").write_bytes(b"second-payload")

    barrier = threading.Barrier(2, timeout=3.0)
    events: list[str] = []
    lock = threading.Lock()

    def fake_put(tag, key, file, key_is_full=False, immutable=False):
        name = key.rsplit("/", 1)[-1]
        with lock:
            events.append(name)
        if not name.startswith("handoff-"):
            barrier.wait()

    monkeypatch.setattr(r2, "put", fake_put)
    monkeypatch.setattr(handoff, "_committed_receipts", lambda _prefix: {})

    receipt = handoff.stage("v1.2.3", "b" * 40, "win32-bundle", built, ["*.msix"])
    assert [row["path"] for row in receipt["files"]] == ["one.msix", "two.msix"]
    assert events[-1] == "handoff-win32-bundle.json"
    assert sorted(events[:-1]) == ["one.msix", "two.msix"]


def test_put_object_skips_whole_file_sha256_before_multipart_upload(tmp_path, monkeypatch):
    payload = tmp_path / "large.msixbundle"
    payload.write_bytes(b"z" * 128)
    uploaded: list[str] = []

    def fail_whole_hash(_path):
        raise AssertionError("multipart upload should not hash the entire file upfront")

    from scripts.releases import r2_multipart

    monkeypatch.setattr(r2, "file_sha256", fail_whole_hash)
    monkeypatch.setattr(
        r2_multipart,
        "upload_file",
        lambda url, path, size, creds, ct, extra, part_size: uploaded.append(path),
    )

    r2.put_object(
        {"access_key_id": "k", "secret_key": "s"},
        "https://acct.r2.cloudflarestorage.com",
        "bucket",
        "releases/tag/v1.2.3/large.msixbundle",
        str(payload),
        "20261209T000000Z",
        "application/octet-stream",
        fetcher=lambda **kwargs: r2.Response(200, [("content-length", "128")], b""),
        multipart_part_size=64,
    )
    assert uploaded == [str(payload)]


def test_a_rebuild_replaces_an_unpublished_partial_stage_but_not_a_published_one(tmp_path, request):
    """rc.2-v1.0.2: attempt 1 left the feed yml and blockmaps before an upload timed out; the
    rebuild's different bytes must replace them, while published receipts stay immutable."""
    server = request.getfixturevalue("r2_server")
    tag, commit, prefix = "rc.2-v1.0.2", "a" * 40, "releases/tag/rc.2-v1.0.2/"
    root = tmp_path / "built"
    root.mkdir()
    (root / "Hermes-mac-arm64.zip").write_bytes(b"rebuilt zip bytes")
    (root / "Hermes-mac-arm64.zip.blockmap").write_bytes(b"rebuilt blockmap")
    (root / "arm64-stable-mac.yml").write_bytes(b"rebuilt feed")
    # Leftovers of the dead attempt, and another leg's published files.
    server.store[prefix + "Hermes-mac-arm64.zip.blockmap"] = (b"attempt-1 blockmap", '"old"')
    server.store[prefix + "arm64-stable-mac.yml"] = (b"attempt-1 feed", '"old"')
    other = {"schema": 1, "tag": tag, "commit": commit, "name": "win32-x64",
             "files": [{"path": "app.msix", "size": 3, "sha256": "0" * 64}]}
    server.store[prefix + "handoff-win32-x64.json"] = (json.dumps(other).encode(), '"r"')
    stage = lambda: handoff.stage(tag, commit, "darwin-arm64", root, ["*.zip", "*.blockmap", "*-mac.yml"])

    stage()
    for name in ("Hermes-mac-arm64.zip", "Hermes-mac-arm64.zip.blockmap", "arm64-stable-mac.yml"):
        assert server.store[prefix + name][0] == (root / name).read_bytes()
    assert server.store[prefix + "handoff-win32-x64.json"][0] == json.dumps(other).encode()

    # A rerun of a finished stage uploads nothing.
    server.requests.clear()
    stage()
    assert not [method for method, _, _ in server.requests if method in {"PUT", "POST"}]

    # Once published, different bytes fail instead of rewriting what the receipt names.
    (root / "arm64-stable-mac.yml").write_bytes(b"third build")
    with pytest.raises(ValueError, match="already published"):
        stage()
    assert server.store[prefix + "arm64-stable-mac.yml"][0] == b"rebuilt feed"


def test_a_commit_build_stage_never_replaces_a_file_another_stager_may_commit(tmp_path, request):
    """Two commit builds of one SHA can stage releases/commit/<sha>/ at once, so a file there
    without a receipt yet is never replaced: the second stage fails instead of swapping bytes."""
    server = request.getfixturevalue("r2_server")
    commit = "c" * 40
    prefix = f"releases/commit/{commit}/"
    root = tmp_path / "built"
    root.mkdir()
    (root / "Hermes-mac-arm64.zip").write_bytes(b"second build")
    server.store[prefix + "Hermes-mac-arm64.zip"] = (b"first build", '"first"')
    with pytest.raises(ValueError, match="checksum mismatch"):
        handoff.stage_commit_build(commit, "darwin-arm64", root, ["*.zip"])
    assert server.store[prefix + "Hermes-mac-arm64.zip"][0] == b"first build"
