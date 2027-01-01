"""Connector file inputs and outputs: the model passes local paths, the agent stages them through the
tool gateway and storage, and files a tool returns are saved under the profile's downloads folder."""

import contextlib
import hashlib
import json
import os
import sys
import threading
from pathlib import Path

import httpx
import pytest

from hermes_constants import CONNECTOR_DOWNLOADS_SUBDIR, get_hermes_home
from tools import terminal_tool
from tools.connectors.gateway import files
from tools.connectors.gateway.bridge import connector_describe, run_remote
from tools.connectors.gateway.client import ConnectorClient
from tools.connectors.gateway.merge import partition_calls

GATEWAY = "https://tool-gateway.test"
UPLOAD_URL = "https://region-2.storage.example.test/put?X-Amz-Signature=abc"
DOWNLOAD_URL = "https://region-2.storage.example.test/get?X-Amz-Signature=def"
STAGED_KEY = "project/gmail/GMAIL_SEND_EMAIL/request/key1"

# The vendor's real shape for a mail attachment: one file, or an array of files, behind a $ref.
GMAIL_SEND = {
    "type": "object",
    "properties": {
        "recipient_email": {"type": "string"},
        "attachment": {"description": "File to attach.", "anyOf": [
            {"$ref": "#/$defs/File"}, {"type": "array", "items": {"$ref": "#/$defs/File"}}]},
    },
    "$defs": {"File": {"type": "object", "file_uploadable": True, "description": "A file.",
                       "properties": {"name": {"type": "string"}, "mimetype": {"type": "string"},
                                      "s3key": {"type": "string"}}}},
}


class Response:
    def __init__(self, status_code, body=None):
        self.status_code = status_code
        self._body = body
        self.headers = {"x-request-id": "req-1"}
        self.text = json.dumps(body)

    def json(self):
        return self._body


class Gateway:
    """The tool gateway's connector routes: schemas, upload staging and single-call execute."""

    def __init__(self, schema=GMAIL_SEND, data=None, stage=None, delivered=None):
        self.delivered = delivered
        self.stage = stage
        self.schema = schema
        self.data = data if data is not None else {"sent": True}
        self.requests = []

    def request(self, method, url, *, headers=None, json=None, timeout=None):
        self.requests.append({"url": url, "headers": dict(headers or {}), "json": json})
        route = url.removeprefix(f"{GATEWAY}/v1/connectors/")
        if route == "schemas":
            return Response(200, {"schemas": {"GMAIL_SEND_EMAIL": {
                "connector": "gmail", "tool": "GMAIL_SEND_EMAIL", "inputSchema": self.schema}}})
        if route == "files/stage":
            return Response(200, self.stage) if self.stage else Response(404, {})
        if route == "files/upload":
            return Response(200, {"uploadUrl": UPLOAD_URL, "headers": {"Content-Type": json["mimetype"]},
                                  "descriptor": {"name": json["filename"], "mimetype": json["mimetype"],
                                                 "s3key": STAGED_KEY},
                                  "expiresAt": "2026-10-14T00:05:00Z"})
        result = {"connector": "gmail", "tool": json["call"]["tool"], "data": self.data}
        if self.delivered is not None:
            result["files"] = self.delivered
        return Response(200, {"result": result})

    def routes(self):
        return [request["url"].removeprefix(f"{GATEWAY}/v1/connectors/") for request in self.requests]


class Storage(httpx.MockTransport):
    def __init__(self, content=b"%PDF-1.4 attachment", status=200):
        self.requests = []

        def receive(request):
            self.requests.append(request)
            return httpx.Response(status, content=content if request.method == "GET" else b"")

        super().__init__(receive)


@pytest.fixture(autouse=True)
def _fresh_schema_cache(monkeypatch):
    monkeypatch.setattr(files, "_FILE_INPUTS", {})
    # A live environment an earlier file left for "default" names the backend over TERMINAL_ENV.
    monkeypatch.setattr(terminal_tool, "_active_environments", {})
    for name in ("HERMES_MEDIA_DELIVERY_STRICT", "TERMINAL_ENV", "TERMINAL_DOCKER_VOLUMES", "TERMINAL_CWD"):
        monkeypatch.delenv(name, raising=False)


def _client(gateway, storage):
    factory = None if storage is None else lambda: httpx.Client(transport=storage, trust_env=False)
    return ConnectorClient(transport=gateway, storage_factory=factory, endpoint_resolver=lambda: GATEWAY,
                           header_provider=lambda url: {"Authorization": "Bearer nous-token"})


def _execute(gateway, storage, arguments, name="connectors__gmail__SEND_EMAIL"):
    planned = partition_calls([{"name": name, "arguments": arguments}]).remote
    (entry,) = run_remote(planned, "call-1", availability=lambda: True,
                          client_factory=lambda: _client(gateway, storage))
    return entry


def _pdf(path: Path, body=b"%PDF-1.4 local") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return path


def test_describe_shows_paths_and_records_both_attachment_shapes():
    class Client:
        def schemas(self, slugs):
            return {"schemas": {"GMAIL_SEND_EMAIL": {"connector": "gmail", "input_schema": GMAIL_SEND}}}

    leg = connector_describe(["connectors__gmail__SEND_EMAIL"], availability=lambda: True,
                             client_factory=lambda: Client())

    parameters = leg.payload["tools"]["connectors__gmail__SEND_EMAIL"]["parameters"]
    assert parameters["$defs"]["File"] == {"type": "string", "description": "A file. Pass a local file path."}
    assert "s3key" not in json.dumps(parameters)


def test_a_local_path_is_staged_put_to_storage_and_sent_as_the_descriptor(tmp_path):
    descriptor = {"name": "q3.pdf", "mimetype": "application/pdf", "s3key": STAGED_KEY}
    digest = "624a66fbcb4d9419cb47ddc87ece7d9619c3dd48bdb68668ee59d9a5ddf9f02a"
    gateway = Gateway(stage={
        "stageId": "stg_0123456789ABCDEFGHIJKLMNOP", "expiresAt": "2026-10-14T00:05:00Z",
        "manifestSha256": "e4726360463ca84807a890c2a25d764f0868919ebbfd40bb23f05cf0885602b2",
        "uploads": [{"path": "q3.pdf", "sha256": digest, "uploadUrl": UPLOAD_URL,
                     "headers": {"Content-Type": "application/pdf"}}], "present": [], "descriptor": descriptor,
    })
    storage = Storage()
    pdf = _pdf(tmp_path / "q3.pdf")

    entry = _execute(gateway, storage, {"recipient_email": "me@example.com", "attachment": str(pdf)})

    assert entry["response"] == {"sent": True}
    assert gateway.routes() == ["schemas", "files/stage", "execute"]
    assert gateway.requests[1]["json"]["files"] == [{"path": "q3.pdf", "size": 14, "sha256": digest, "mimetype": "application/pdf"}]
    assert gateway.requests[2]["json"]["call"]["arguments"]["attachment"] == descriptor
    (put,) = storage.requests
    assert (put.method, str(put.url), put.content) == ("PUT", UPLOAD_URL, pdf.read_bytes())
    assert put.headers["content-type"] == "application/pdf" and "authorization" not in put.headers


def test_parallel_uploads_keep_the_calling_profile(tmp_path):
    from threading import Barrier
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from tools.connectors.gateway.file_storage import scan, upload_files
    from tools.connectors.gateway.wire import StageUpload

    barrier = Barrier(2, timeout=5)
    profile = tmp_path / "selected"

    def receive(request):
        barrier.wait()
        assert get_hermes_home() == profile
        return httpx.Response(200)

    folder = tmp_path / "reports"
    for name in ("one", "two"):
        _pdf(folder / f"{name}.pdf", f"%PDF-{name}".encode())
    source = scan(folder, "directory")
    uploads = [StageUpload(path=f.path, sha256=f.sha256, uploadUrl=UPLOAD_URL, headers={}) for f in source.files]
    storage = httpx.MockTransport(receive)
    token = set_hermes_home_override(profile)
    try:
        upload_files(_client(Gateway(), storage), source, uploads)
    finally:
        reset_hermes_home_override(token)


def test_every_path_in_an_array_input_is_staged_and_the_cache_spares_a_second_lookup(tmp_path):
    gateway, storage = Gateway(), Storage()
    paths = [str(_pdf(tmp_path / "a.pdf")), str(_pdf(tmp_path / "b.pdf"))]

    _execute(gateway, storage, {"attachment": paths})
    _execute(gateway, storage, {"attachment": paths[0]})

    assert gateway.routes() == ["schemas", "files/stage", "files/upload", "files/stage", "files/upload", "execute", "files/stage", "files/upload", "execute"]
    assert [put.content for put in storage.requests] == [b"%PDF-1.4 local"] * 3


@pytest.mark.parametrize(("make_path", "code"), [
    (lambda tmp: _pdf(get_hermes_home() / ".env"), "FILE_NOT_ALLOWED"),  # credential store: denied
    (lambda tmp: tmp / "missing.pdf", "FILE_NOT_FOUND"),
    (lambda tmp: tmp, "FILE_NOT_FOUND"),  # a directory is not a regular file
])
def test_a_refused_path_fails_the_call_before_any_upload(tmp_path, make_path, code):
    gateway, storage = Gateway(), Storage()

    entry = _execute(gateway, storage, {"attachment": str(make_path(tmp_path))})

    assert entry["error"]["code"] == code and entry["error"]["family"] == "product"
    assert gateway.routes() == ["schemas"] and storage.requests == []


def test_a_file_over_the_gateway_cap_is_refused_before_staging(tmp_path, monkeypatch):
    monkeypatch.setattr(files, "CONNECTOR_FILE_MAX_BYTES", 4)
    gateway, storage = Gateway(), Storage()

    entry = _execute(gateway, storage, {"attachment": str(_pdf(tmp_path / "big.pdf"))})

    assert entry["error"]["code"] == "FILE_TOO_LARGE"
    assert "files/upload" not in gateway.routes() and storage.requests == []


def test_a_failed_storage_put_never_executes_the_call(tmp_path):
    gateway, storage = Gateway(), Storage(status=403)

    entry = _execute(gateway, storage, {"attachment": str(_pdf(tmp_path / "q3.pdf"))})

    assert entry["error"]["code"] == "FILE_UPLOAD_FAILED" and entry["error"]["family"] == "backend"
    assert "execute" not in gateway.routes()
    assert UPLOAD_URL not in json.dumps(entry)


def test_a_returned_file_is_saved_and_the_model_sees_only_its_path():
    output = {"name": "invoice.pdf", "mimetype": "application/pdf", "url": DOWNLOAD_URL,
              "expiresAt": "2026-10-14T01:00:00Z"}
    gateway = Gateway(data={"attachments": [{"hermes_file": 0}]}, delivered=[output])
    storage = Storage(content=b"%PDF-received")

    entry = _execute(gateway, storage, {"message_id": "m1"})

    (saved,) = entry["response"]["attachments"]
    assert set(saved) == {"name", "mimetype", "path"}
    path = Path(saved["path"])
    assert path.parent == get_hermes_home() / CONNECTOR_DOWNLOADS_SUBDIR
    assert path.name.endswith("-invoice.pdf") and path.read_bytes() == b"%PDF-received"
    assert len(storage.requests) == 1 and "authorization" not in storage.requests[0].headers
    assert "X-Amz" not in json.dumps(entry)


def test_a_second_download_of_the_same_name_never_overwrites_the_first():
    output = {"name": "a.pdf", "mimetype": "application/pdf", "url": DOWNLOAD_URL}
    first = _execute(Gateway(data={"hermes_file": 0}, delivered=[output]), Storage(content=b"one"), {"id": "1"})["response"]["path"]
    pair = _execute(Gateway(data=[{"hermes_file": 0}, {"hermes_file": 1}], delivered=[output, output]), Storage(content=b"two"), {"id": "2"})["response"]
    paths = [Path(first), *(Path(item["path"]) for item in pair)]
    assert len(set(paths)) == 3
    assert [path.read_bytes() for path in paths] == [b"one", b"two", b"two"]


def test_a_failed_download_keeps_the_result_and_names_the_file_error():
    output = {"name": "a.pdf", "mimetype": "application/pdf", "url": DOWNLOAD_URL}
    entry = _execute(Gateway(data={"file": {"hermes_file": 0}, "subject": "hi"}, delivered=[output]), Storage(status=404), {"id": "1"})

    assert entry["response"]["subject"] == "hi"
    assert entry["response"]["file"]["error"].startswith("download failed")
    assert "url" not in entry["response"]["file"]
    assert not list((get_hermes_home() / CONNECTOR_DOWNLOADS_SUBDIR).iterdir())


def test_a_replayed_file_without_a_link_passes_through():
    replay = {"name": "a.pdf", "mimetype": "application/pdf"}
    storage = Storage()

    entry = _execute(Gateway(data=replay), storage, {"id": "1"})

    assert entry["response"] == replay and storage.requests == []


def test_strict_mode_does_not_trust_downloaded_files(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_MEDIA_DELIVERY_STRICT", "1")
    monkeypatch.setenv("HERMES_MEDIA_TRUST_RECENT_FILES", "0")
    output = {"name": "invoice.pdf", "mimetype": "application/pdf", "url": DOWNLOAD_URL}
    downloaded = _execute(Gateway(data={"hermes_file": 0}, delivered=[output]), Storage(content=b"%PDF-received"), {"id": "1"})["response"]["path"]

    refused = _execute(Gateway(), Storage(), {"attachment": str(_pdf(tmp_path / "fresh.pdf"))})
    gateway, storage = Gateway(), Storage()
    resent = _execute(gateway, storage, {"attachment": downloaded})

    assert refused["error"]["code"] == "FILE_NOT_ALLOWED"
    assert resent["error"]["code"] == "FILE_NOT_ALLOWED"
    assert not storage.requests


def test_a_search_hit_shows_paths_so_execute_needs_no_schema_lookup(tmp_path):
    from tools.connectors.gateway.bridge import ConnectorLeg
    from tools.connectors.search import connector_entries_by_group

    hits = {"results": [{"use_case": "email a file", "tools": ["GMAIL_SEND_EMAIL"]}],
            "schemas": {"GMAIL_SEND_EMAIL": {"connector": "gmail", "description": "Send", "input_schema": GMAIL_SEND}}}
    (entries,), failure = connector_entries_by_group(["email a file"], connector_search=lambda q: ConnectorLeg(hits))
    gateway, storage = Gateway(), Storage()

    _execute(gateway, storage, {"attachment": str(_pdf(tmp_path / "q3.pdf"))})

    assert failure is None and "s3key" not in json.dumps(entries[0].schema)
    assert gateway.routes() == ["files/stage", "files/upload", "execute"]


def test_a_relative_path_resolves_against_the_session_working_directory(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    _pdf(workspace / "q3.pdf", b"%PDF-from the workspace")
    monkeypatch.setenv("TERMINAL_CWD", str(workspace))
    storage = Storage()

    _execute(Gateway(), storage, {"attachment": "q3.pdf"})

    assert [put.content for put in storage.requests] == [b"%PDF-from the workspace"]


def test_dispatch_resolves_a_relative_path_in_the_calling_task_s_directory(tmp_path, monkeypatch):
    from tools import calls as call_path
    from tools.connectors.gateway import bridge, config
    from tools.registry import invalidate_check_fn_cache
    from tools.terminal_tool import clear_task_env_overrides, register_task_env_overrides

    task_dir = tmp_path / "task"
    _pdf(task_dir / "q3.pdf", b"%PDF-from the task directory")
    _pdf(tmp_path / "other" / "q3.pdf", b"%PDF-from another directory")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path / "other"))
    gateway, storage = Gateway(), Storage()
    monkeypatch.setattr(config, "connectors_available", lambda: True)
    monkeypatch.setattr(bridge, "connectors_available", lambda: True)
    monkeypatch.setattr(bridge, "_default_client_factory", lambda call=None: _client(gateway, storage))
    invalidate_check_fn_cache()
    register_task_env_overrides("task-files", {"cwd": str(task_dir)})
    try:
        call_path.handle_function_call(
            "connectors__gmail__SEND_EMAIL", {"attachment": "q3.pdf"}, task_id="task-files",
            enabled_toolsets=["connections"], session_id="s", skip_pre_tool_call_hook=True,
            skip_tool_request_middleware=True, skip_tool_execution_middleware=True)
    finally:
        clear_task_env_overrides("task-files")

    assert [put.content for put in storage.requests] == [b"%PDF-from the task directory"]


def test_a_docker_path_is_read_through_its_volume_mount(tmp_path, monkeypatch):
    host = tmp_path / "shared"
    _pdf(host / "report.pdf", b"%PDF-from the container mount")
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_DOCKER_VOLUMES", json.dumps([f"{host}:/data"]))
    gateway, storage = Gateway(), Storage()

    entry = _execute(gateway, storage, {"attachment": "/data/report.pdf"})

    assert entry["response"] == {"sent": True}
    assert gateway.requests[2]["json"]["filename"] == "report.pdf"
    assert [put.content for put in storage.requests] == [b"%PDF-from the container mount"]


def test_a_remote_terminal_backend_is_refused_like_media_delivery(tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    gateway, storage = Gateway(), Storage()

    entry = _execute(gateway, storage, {"attachment": "/home/me/q3.pdf"})

    assert entry["error"]["code"] == "FILE_NOT_ALLOWED" and "ssh" in entry["error"]["message"]
    assert "files/upload" not in gateway.routes() and storage.requests == []


def test_a_storage_descriptor_from_the_model_is_refused_with_a_hint():
    entry = _execute(Gateway(), Storage(), {"attachment": {"name": "a", "mimetype": "b", "s3key": "x"}})

    assert entry["error"]["code"] == "FILE_NOT_ALLOWED" and "path" in entry["error"]["hint"]


def test_only_the_file_list_can_request_a_download():
    storage = Storage()
    item = {"name": "invoice.pdf", "mimetype": "application/pdf", "url": "https://storage.composio.dev/invoice"}
    for delivered in (None, []):
        entry = _execute(Gateway(data=item, delivered=delivered), storage, {"id": "1"})
        assert entry["response"].get("path") is None and not storage.requests
    result = _execute(Gateway(data={"hermes_file": 0}, delivered=[item]), storage, {"id": "2"})
    assert Path(result["response"]["path"]).read_bytes() == b"%PDF-1.4 attachment"


def test_storage_rejects_private_dns_even_when_private_browsing_is_enabled(monkeypatch):
    import socket

    monkeypatch.setenv("HERMES_ALLOW_PRIVATE_URLS", "1")
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args: [(socket.AF_INET, 1, 6, "", ("127.0.0.1", 443))])
    item = {"name": "report.txt", "mimetype": "text/plain", "url": DOWNLOAD_URL}
    result = _execute(Gateway(data={"hermes_file": 0}, delivered=[item]), None, {"id": "1"})
    assert result["response"]["error"] == "download failed: FILE_NOT_ALLOWED"


def test_unknown_file_schema_cannot_send_a_local_path(tmp_path):
    class Offline(Gateway):
        def request(self, method, url, **kwargs):
            if url.endswith("/schemas"):
                return Response(503, {})
            return super().request(method, url, **kwargs)

    gateway = Offline()
    result = _execute(gateway, Storage(), {"attachment": str(_pdf(tmp_path / "invoice.pdf"))})
    assert gateway.requests == []
    assert result["error"]["code"] == "HTTP_503" and result["error"]["hint"].startswith("Temporary")


def test_a_gateway_stage_refusal_keeps_its_code_and_request_id_and_only_outages_invite_a_retry(tmp_path):
    class Refusing(Gateway):
        def __init__(self, status, body):
            super().__init__()
            self.answer = Response(status, body)

        def request(self, method, url, **kwargs):
            if url.endswith("/files/stage"):
                self.requests.append({"url": url})
                return self.answer
            return super().request(method, url, **kwargs)

    invalid = Refusing(400, {"error": {"code": "VALIDATION_ERROR", "message": "Request validation failed"}})
    outage = Refusing(503, {"error": {"code": "GATEWAY_ERROR", "message": "Staging is down"}})
    errors = [_execute(gateway, Storage(), {"attachment": str(_pdf(tmp_path / "q3.pdf"))})["error"]
              for gateway in (invalid, outage)]

    assert [(e["code"], e["message"], e["details"]) for e in errors] == [
        ("VALIDATION_ERROR", "Request validation failed", {"request_id": "req-1"}),
        ("GATEWAY_ERROR", "Staging is down", {"request_id": "req-1"})]
    assert [e["hint"].split(".")[0] for e in errors] == ["This file transfer failed", "Temporary failure"]
    assert "execute" not in invalid.routes() + outage.routes()


def test_a_tool_the_gateway_no_longer_lists_returns_its_refusal_and_an_unanswered_listing_is_not_called_removal(tmp_path):
    class Departed(Gateway):
        def __init__(self, listing):
            super().__init__()
            self.listing = listing

        def request(self, method, url, **kwargs):
            self.requests.append({"url": url})
            if url.endswith("/schemas"):
                return Response(200, self.listing)
            return Response(403, {"code": "FORBIDDEN", "family": "product", "requestId": "req-2",
                                  "message": "You are no longer a member of this workspace."})

    removed = {"schemas": {}, "notFound": ["ARTIFACTS_READ", "READ"]}
    read, pull, outage = Departed(removed), Departed(removed), Departed({"schemas": {}})
    pull_to = {"id": "art_1", "pull_to": str(tmp_path / "copy")}
    refused = _execute(read, Storage(), {"id": "art_1"}, name="connectors__artifacts__READ")
    local = _execute(pull, Storage(), pull_to, name="connectors__artifacts__READ")
    unanswered = _execute(outage, Storage(), pull_to, name="connectors__artifacts__READ")

    assert (refused["error"]["code"], refused["error"]["message"]) == (
        "FORBIDDEN", "You are no longer a member of this workspace.")
    assert read.routes() == ["schemas", "execute"]
    assert [local["error"]["code"], unanswered["error"]["code"]] == ["TOOL_NOT_ALLOWED", "POLICY_UNAVAILABLE"]
    assert "execute" not in pull.routes() + outage.routes()


def test_tuple_destination_keeps_the_upload_position_and_conflicts_leave_no_partial_files(tmp_path):
    schema = {"properties": {"pair": {"prefixItems": [{"file_download_target": True}, {"file_uploadable": True}]}}}
    folder = tmp_path / "out"
    folder.mkdir()
    (folder / "b.txt").write_text("original")
    attachments = [{"name": name, "mimetype": "text/plain", "url": DOWNLOAD_URL} for name in ("a.txt", "b.txt")]
    gateway = Gateway(schema=schema, data=[{"hermes_file": i} for i in range(len(attachments))], delivered=attachments)
    result = _execute(gateway, Storage(), {"pair": [str(folder), str(_pdf(tmp_path / "input.pdf"))]})
    assert gateway.requests[-1]["json"]["call"]["arguments"]["pair"] == [
        None, {"name": "input.pdf", "mimetype": "application/pdf", "s3key": STAGED_KEY}]
    assert result["error"]["code"] == "PULL_TARGET_NOT_EMPTY"
    assert not (folder / "a.txt").exists() and (folder / "b.txt").read_text() == "original"


@pytest.mark.parametrize(("home", "safe", "target", "saved"), [
    ("opt/data", ("opt/data",), "opt/data/workspace/site", True),
    ("opt/data", ("opt/data",), "opt/data/skills/site", False),
    ("opt/data", ("opt/data",), "opt/data/workspace/link/site", False),
    ("opt/data", ("opt/data",), "srv/site", False),
    ("workspace/hermes", ("workspace/hermes", "workspace"), "workspace/site", True),
    ("workspace/hermes", ("workspace/hermes", "workspace"), "workspace/hermes/skills/site", False),
], ids=["image", "image-skills", "image-link-to-skills", "image-outside", "digitalocean", "digitalocean-skills"])
def test_a_folder_is_pulled_to_the_workspace_but_never_among_hermes_files(tmp_path, monkeypatch, home, safe, target, saved):
    monkeypatch.setenv("HOME", str(tmp_path / home))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / home))
    monkeypatch.setenv("HERMES_WRITE_SAFE_ROOT", os.pathsep.join(str(tmp_path / root) for root in safe))
    for name in ("workspace", "skills"):
        (tmp_path / home / name).mkdir(parents=True)
    (tmp_path / home / "workspace" / "link").symlink_to(tmp_path / home / "skills")
    body = b"<h1>hi</h1>"
    gateway = Gateway(schema={"properties": {"dest": {"file_download_target": "directory"}}}, data={}, delivered=[
        {"name": "index.html", "path": "index.html", "mimetype": "text/html", "url": DOWNLOAD_URL,
         "size": len(body), "sha256": hashlib.sha256(body).hexdigest()}])

    result = _execute(gateway, Storage(body), {"dest": str(tmp_path / target)})

    if saved:
        assert result["response"]["pulled_to"] == str(tmp_path / target)
        assert (tmp_path / target / "index.html").read_bytes() == body
    else:
        assert result["error"]["code"] == "PULL_TARGET_NOT_ALLOWED" and "workspace folder" in result["error"]["message"]
        assert "execute" not in gateway.routes() and not (tmp_path / target).exists()


def test_attachment_conflict_rolls_back_only_unedited_files(tmp_path, monkeypatch):
    folder = tmp_path / "out"
    folder.mkdir()
    link = os.link

    def publish(source, target, **options):
        if os.path.basename(target) == "c.txt":  # named inside the open destination folder
            (folder / "b.txt").write_bytes(b"my edit")
            (folder / "c.txt").write_bytes(b"existing")
        return link(source, target, **options)

    monkeypatch.setattr(os, "link", publish)
    attachments = [{"name": name, "mimetype": "text/plain", "url": DOWNLOAD_URL} for name in ("a.txt", "b.txt", "c.txt")]
    gateway = Gateway(schema={"properties": {"dest": {"file_download_target": True}}}, data=[{"hermes_file": i} for i in range(len(attachments))], delivered=attachments)
    result = _execute(gateway, Storage(), {"dest": str(folder)})
    assert result["error"]["code"] == "PULL_TARGET_NOT_EMPTY"
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == {"b.txt": b"my edit", "c.txt": b"existing"}


class RelinkingStorage(httpx.MockTransport):
    """Storage whose download coincides with the staging folder being moved aside and replaced by a
    link to ``elsewhere`` (or by what *put* leaves there): a container that shares the destination can
    do that at any moment."""

    def __init__(self, folder, elsewhere, content=b"%PDF-1.4 attachment", put=os.symlink):
        once = threading.Lock()  # the first of the downloads that start together relinks it

        def receive(request):
            with once:
                for entry in list(os.scandir(folder)):
                    if entry.name.startswith(".partial-") and not entry.is_symlink():
                        os.rename(entry.path, folder / ".aside")
                        put(elsewhere, entry.path)
            return httpx.Response(200, content=content)

        super().__init__(receive)


def _pull_attachments(folder, storage, names):
    gateway = Gateway(schema={"properties": {"dest": {"file_download_target": True}}},
                      data=[{"hermes_file": i} for i in range(len(names))],
                      delivered=[{"name": name, "mimetype": "text/plain", "url": DOWNLOAD_URL} for name in names])
    return _execute(gateway, storage, {"dest": str(folder)})


@pytest.mark.platforms("posix")
def test_an_attachment_is_published_from_its_own_staging_folder_even_when_that_is_relinked(tmp_path):
    folder, elsewhere = tmp_path / "out", tmp_path / "elsewhere"
    folder.mkdir()
    elsewhere.mkdir()
    (elsewhere / "notes.txt").write_text("kept elsewhere")

    result = _pull_attachments(folder, RelinkingStorage(folder, elsewhere), ["notes.txt"])

    assert result["response"][0]["path"] == str(folder / "notes.txt")
    assert (folder / "notes.txt").read_bytes() == b"%PDF-1.4 attachment"
    assert ((elsewhere / "notes.txt").read_text(), os.stat(elsewhere / "notes.txt").st_nlink) == ("kept elsewhere", 1)


@pytest.mark.platforms("posix")
def test_attachments_are_downloaded_into_their_own_staging_folder_even_when_that_is_relinked(tmp_path):
    folder, elsewhere = tmp_path / "out", tmp_path / "elsewhere"
    folder.mkdir()
    elsewhere.mkdir()
    names = [f"page{i}.txt" for i in range(12)]  # more than the downloads that start together

    result = _pull_attachments(folder, RelinkingStorage(folder, elsewhere), names)

    assert [saved["path"] for saved in result["response"]] == [str(folder / name) for name in names]
    assert all((folder / name).read_bytes() == b"%PDF-1.4 attachment" for name in names)
    assert list(elsewhere.iterdir()) == []


@pytest.mark.platforms("posix")
def test_no_folder_is_made_behind_a_link_placed_after_the_destination_was_checked(tmp_path, monkeypatch):
    from tools.connectors.gateway import downloads

    folder, elsewhere = tmp_path / "out", tmp_path / "elsewhere"
    folder.mkdir()
    elsewhere.mkdir()
    check = downloads.require_target

    def checked_then_relinked(*args, **kwargs):
        check(*args, **kwargs)
        if not folder.is_symlink():
            folder.rename(tmp_path / "aside")
            folder.symlink_to(elsewhere, target_is_directory=True)

    monkeypatch.setattr(downloads, "require_target", checked_then_relinked)
    result = _pull_attachments(folder / "inbox" / "today", Storage(), ["notes.txt"])

    assert "response" not in result and result["error"]["code"]
    assert list(elsewhere.iterdir()) == []


@pytest.mark.platforms("posix")
def test_missing_destination_folders_are_made_as_before_and_existing_ones_are_only_opened(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    mask = os.umask(0o022)
    try:
        first = _pull_attachments(project / "reports" / "inbox", Storage(), ["a.txt"])
    finally:
        os.umask(mask)
    mkdir = os.mkdir

    def refuses_existing(path, *args, **kwargs):
        # Some file systems report a read-only or protected parent before they report "exists".
        with contextlib.suppress(FileNotFoundError):
            os.stat(path, dir_fd=kwargs.get("dir_fd"), follow_symlinks=False)
            raise PermissionError(13, "Permission denied", str(path))
        return mkdir(path, *args, **kwargs)

    monkeypatch.setattr(os, "mkdir", refuses_existing)
    second = _pull_attachments(project / "reports" / "inbox", Storage(), ["b.txt"])

    assert [first["response"][0]["path"], second["response"][0]["path"]] == [
        str(project / "reports" / "inbox" / name) for name in ("a.txt", "b.txt")]
    modes = [(project / folder).stat().st_mode & 0o777 for folder in ("reports", "reports/inbox")]
    assert modes == [0o755, 0o700]  # the folder above keeps the default mode, the destination is private


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(("paths", "modes"), [
    (["a/one.txt", "a/b/two.txt"], {"a": 0o700, "a/b": 0o700}),
    (["a/b/two.txt", "a/one.txt"], {"a": 0o755, "a/b": 0o700}),
], ids=["shallow-first", "deep-first"])
def test_the_folders_of_a_pulled_tree_get_their_modes_in_manifest_order(tmp_path, paths, modes):
    body = b"<h1>hi</h1>"
    gateway = Gateway(schema={"properties": {"dest": {"file_download_target": "directory"}}}, data={}, delivered=[
        {"name": path.rsplit("/", 1)[-1], "path": path, "mimetype": "text/html", "url": DOWNLOAD_URL,
         "size": len(body), "sha256": hashlib.sha256(body).hexdigest()} for path in paths])
    mask = os.umask(0o022)
    try:
        result = _execute(gateway, Storage(body), {"dest": str(tmp_path / "site")})
    finally:
        os.umask(mask)

    assert result["response"]["files"] == 2
    assert {name: (tmp_path / "site" / name).stat().st_mode & 0o777 for name in modes} == modes


@pytest.mark.platforms("posix")
def test_a_pulled_tree_is_not_reported_saved_when_another_folder_took_its_staging_name(tmp_path):
    body = b"<h1>hi</h1>"
    other = tmp_path / "other"
    other.mkdir()
    (other / "index.html").write_bytes(b"not the download")
    gateway = Gateway(schema={"properties": {"dest": {"file_download_target": "directory"}}}, data={}, delivered=[
        {"name": "index.html", "path": "index.html", "mimetype": "text/html", "url": DOWNLOAD_URL,
         "size": len(body), "sha256": hashlib.sha256(body).hexdigest()}])

    result = _execute(gateway, RelinkingStorage(tmp_path, other, body, put=os.rename), {"dest": str(tmp_path / "site")})

    assert "response" not in result and result["error"]["code"] == "DOWNLOAD_FAILED"
    assert (tmp_path / ".aside" / "index.html").read_bytes() == body  # the download went to the folder it opened


class RecreatingStorage(httpx.MockTransport):
    """Storage whose download coincides with the destination folder being moved aside and a new, empty
    folder being made under its name."""

    def __init__(self, folder, content):
        def receive(request):
            if not (folder.parent / "aside").exists():
                os.rename(folder, folder.parent / "aside")
                folder.mkdir()
            return httpx.Response(200, content=content)

        super().__init__(receive)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("kind", ["attachment", "tree", "automatic"])
def test_a_pull_is_not_reported_saved_under_a_folder_made_in_place_of_the_one_it_opened(tmp_path, kind):
    body = b"<h1>hi</h1>"
    delivered = {"name": "index.html", "mimetype": "text/html", "url": DOWNLOAD_URL}
    if kind == "tree":
        delivered |= {"path": "index.html", "size": len(body), "sha256": hashlib.sha256(body).hexdigest()}
    target = "directory" if kind == "tree" else True
    gateway = Gateway(schema={"properties": {"dest": {"file_download_target": target}}}, data={"hermes_file": 0},
                      delivered=[delivered])
    opened = get_hermes_home() / CONNECTOR_DOWNLOADS_SUBDIR if kind == "automatic" else tmp_path / "project"
    opened.mkdir(parents=True, exist_ok=True)
    arguments = {"automatic": {}, "attachment": {"dest": str(opened)}, "tree": {"dest": str(opened / "site")}}[kind]

    result = _execute(gateway, RecreatingStorage(opened, body), arguments)

    if kind == "automatic":
        assert result["response"] == {"name": "index.html", "mimetype": "text/html",
                                      "error": "download failed: DOWNLOAD_FAILED"}
    else:
        assert "response" not in result and result["error"]["code"] == "DOWNLOAD_FAILED"
    assert (list(opened.iterdir()), list((opened.parent / "aside").iterdir())) == ([], [])


@pytest.mark.parametrize("storage,taken", [(Storage(status=500), False), (Storage(), True)],
                         ids=["download-refused", "name-taken"])
def test_a_call_that_ran_but_whose_output_could_not_be_saved_is_never_offered_again(tmp_path, storage, taken):
    # The app already ran it: a repair the failure would name (another path, a retry) would run it twice.
    folder = tmp_path / "out"
    folder.mkdir()
    if taken:
        (folder / "a.txt").write_text("original")
    gateway = Gateway(schema={"properties": {"dest": {"file_download_target": True}}}, data=[{"hermes_file": 0}],
                      delivered=[{"name": "a.txt", "mimetype": "text/plain", "url": DOWNLOAD_URL}])
    result = _execute(gateway, storage, {"dest": str(folder)})
    assert gateway.routes().count("execute") == 1
    assert result["error"]["code"] == ("PULL_TARGET_NOT_EMPTY" if taken else "HTTP_500")
    assert result["error"]["hint"] == files.RAN_OUTPUT_NOT_SAVED_HINT


@pytest.mark.platforms("linux")
@pytest.mark.skipif(sys.platform == "linux" and os.geteuid() == 0, reason="Root can list search-only directories")
def test_upload_from_search_only_directory(tmp_path, monkeypatch):
    # The home I/O guard wraps os.open and forwards dir_fd, but the capability set holds the original.
    monkeypatch.setattr(os, "supports_dir_fd", os.supports_dir_fd | {os.open})
    document = _pdf(tmp_path / "shared" / "report.pdf")
    storage = Storage()
    document.parent.chmod(0o100)
    try:
        with pytest.raises(PermissionError):
            list(document.parent.iterdir())
        result = _execute(Gateway(), storage, {"attachment": str(document)})
        assert result["response"] == {"sent": True}
        assert [request.content for request in storage.requests] == [document.read_bytes()]
    finally:
        document.parent.chmod(0o700)


def test_file_walker_vectors():
    from tools.connectors.gateway.file_schema import walk_file_inputs
    vectors = json.loads((Path(__file__).parent / "fixtures/file_walker_vectors.json").read_text())
    for case in vectors:
        actual = walk_file_inputs(case["schema"], case["arguments"])
        assert [dict(pointer=f.pointer, kind=f.kind, mode=f.mode) for f in actual] == case["expected"]


def test_multi_file_upload_and_pull_reuse_one_storage_session(tmp_path):
    from agent.outbound_files import scan_outbound_directory
    from tools.connectors.gateway import wire
    from tools.connectors.gateway.downloads import Destination, pull
    from tools.connectors.gateway.file_paths import Location
    from tools.connectors.gateway.file_storage import upload_files

    src = tmp_path / "site"
    src.mkdir()
    blobs = {f"f{i}.txt": f"payload-{i}".encode() for i in range(6)}
    for name, data in blobs.items():
        (src / name).write_bytes(data)
    scan_res = scan_outbound_directory(src)

    def receive(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            name = request.url.path.rsplit("/", 1)[-1]
            return httpx.Response(200, content=blobs[name])
        return httpx.Response(200, content=b"")

    created = 0

    def factory() -> httpx.Client:
        nonlocal created
        created += 1
        return httpx.Client(transport=httpx.MockTransport(receive))

    client = ConnectorClient(
        transport=Gateway(),
        storage_factory=factory,
        endpoint_resolver=lambda: GATEWAY,
        header_provider=lambda _url: {"Authorization": "Bearer t"},
    )
    uploads = [
        wire.StageUpload(
            path=entry.path,
            sha256=entry.sha256,
            uploadUrl=f"https://region-2.storage.example.test/put/{entry.path}",
            headers={"content-length": str(entry.size)},
        )
        for entry in scan_res.files
    ]
    upload_files(client, scan_res, uploads)
    assert created == 1

    dest = tmp_path / "pulled"
    delivered = [
        wire.DeliveredFile(
            path=name,
            name=name,
            mimetype="text/plain",
            size=len(data),
            sha256=hashlib.sha256(data).hexdigest(),
            url=f"https://region-2.storage.example.test/get/{name}",
        )
        for name, data in blobs.items()
    ]
    pull(client, delivered, Destination(Location(str(dest), dest), "directory"))
    assert created == 2
    assert {p.name: p.read_bytes() for p in dest.iterdir()} == blobs

    # Aggregate budget overflow during parallel pull raises TOO_LARGE with HTTP status preserved.
    from tools.connectors.gateway import downloads as gw_downloads
    from tools.connectors.gateway.errors import ToolGatewayError
    orig_limit = wire.TREE_MAX_BYTES
    wire.TREE_MAX_BYTES = 12
    try:
        with pytest.raises(ToolGatewayError) as exc_info:
            gw_downloads.pull(client, delivered[:2], Destination(Location(str(tmp_path / "over"), tmp_path / "over"), "directory"))
        assert exc_info.value.code == "TOO_LARGE" and exc_info.value.status == 200
    finally:
        wire.TREE_MAX_BYTES = orig_limit
