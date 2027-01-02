"""Regression tests for the google-workspace review fixes."""
import base64
import email
import email.policy
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "optional-skills/productivity/google-workspace/scripts"


def _load(name, monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.syspath_prepend(str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(f"gw_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeDrive:
    def __init__(self, name, mime="application/pdf"):
        self.meta = {"name": name, "mimeType": mime}

    def files(self):
        return self

    def get(self, **kw):
        return types.SimpleNamespace(execute=lambda: self.meta)



def test_drive_download_does_not_follow_default_name_symlink(monkeypatch, tmp_path):
    """An untrusted Drive name must not overwrite a file through a cwd symlink."""
    api = _load("google_api", monkeypatch, tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("keep", encoding="utf-8")
    try:
        (work / "report.txt").symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable on this host")

    fake = _FakeDrive("report.txt")
    fake.get_media = lambda **_kw: object()
    monkeypatch.chdir(work)
    monkeypatch.setattr(api, "build_service", lambda *_a, **_kw: fake)
    http = types.ModuleType("googleapiclient.http")
    http.MediaIoBaseDownload = lambda *_a, **_kw: pytest.fail("must refuse before download")
    monkeypatch.setitem(sys.modules, "googleapiclient", types.ModuleType("googleapiclient"))
    monkeypatch.setitem(sys.modules, "googleapiclient.http", http)

    with pytest.raises(SystemExit) as exc:
        api.drive_download(types.SimpleNamespace(file_id="F1", output=None, export_mime=None))
    assert exc.value.code == 1
    assert outside.read_text(encoding="utf-8") == "keep"


def test_interrupted_default_download_can_be_retried(monkeypatch, tmp_path, capsys):
    """The refuse-to-overwrite rule must not trip over our own partial file."""
    api = _load("google_api", monkeypatch, tmp_path)
    monkeypatch.chdir(tmp_path)
    fake = _FakeDrive("big.bin")
    fake.get_media = lambda **_kw: object()
    monkeypatch.setattr(api, "build_service", lambda *_a, **_kw: fake)
    network = iter([OSError("connection lost"), None])

    class _Dl:
        def __init__(self, fh, _req):
            self.fh = fh

        def next_chunk(self):
            self.fh.write(b"x")
            if error := next(network):
                raise error
            return None, True

    http = types.ModuleType("googleapiclient.http")
    http.MediaIoBaseDownload = _Dl
    monkeypatch.setitem(sys.modules, "googleapiclient", types.ModuleType("googleapiclient"))
    monkeypatch.setitem(sys.modules, "googleapiclient.http", http)
    args = types.SimpleNamespace(file_id="F1", output=None, export_mime=None)
    with pytest.raises(OSError, match="connection lost"):
        api.drive_download(args)
    api.drive_download(args)
    assert (tmp_path / "big.bin").read_bytes() == b"x"


@pytest.mark.parametrize("output,kept", [(None, b"mine"), ("report.txt", b"theirs")])
def test_only_an_explicit_output_replaces_an_existing_file(monkeypatch, tmp_path, output, kept):
    api = _load("google_api", monkeypatch, tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "report.txt").write_bytes(b"mine")
    fake = _FakeDrive("report.txt")
    fake.get_media = lambda **_kw: object()
    monkeypatch.setattr(api, "build_service", lambda *_a, **_kw: fake)

    class _Dl:
        def __init__(self, fh, _req):
            self.fh = fh

        def next_chunk(self):
            self.fh.write(b"theirs")
            return None, True

    http = types.ModuleType("googleapiclient.http")
    http.MediaIoBaseDownload = _Dl
    monkeypatch.setitem(sys.modules, "googleapiclient", types.ModuleType("googleapiclient"))
    monkeypatch.setitem(sys.modules, "googleapiclient.http", http)
    args = types.SimpleNamespace(file_id="F1", output=output, export_mime=None)
    if output:
        api.drive_download(args)
    else:
        with pytest.raises(SystemExit) as exc:
            api.drive_download(args)
        assert exc.value.code == 1
    assert (tmp_path / "report.txt").read_bytes() == kept


def _reply_args(**kw):
    return types.SimpleNamespace(body="ok", from_header=None, **kw)


def test_reply_honours_reply_to_and_references(monkeypatch, tmp_path):
    api = _load("google_api", monkeypatch, tmp_path)
    original = {"labelIds": ["INBOX"], "payload": {"headers": [
        {"name": "From", "value": "a@x.com"},
        {"name": "Reply-To", "value": "list@x.com"},
        {"name": "Subject", "value": "RE: plan"},
        {"name": "Message-ID", "value": "<m2@x>"},
        {"name": "References", "value": "<m1@x>"},
    ]}}
    m = api._build_reply_message(original, _reply_args())
    assert m["To"] == "list@x.com"
    assert m["Subject"] == "RE: plan"
    assert m["References"] == "<m1@x> <m2@x>"
    assert m["In-Reply-To"] == "<m2@x>"


def test_reply_to_own_sent_message_targets_recipients(monkeypatch, tmp_path):
    api = _load("google_api", monkeypatch, tmp_path)
    original = {"labelIds": ["SENT"], "payload": {"headers": [
        {"name": "From", "value": "me@x.com"},
        {"name": "To", "value": "bob@y.com"},
        {"name": "Subject", "value": "plan"},
    ]}}
    m = api._build_reply_message(original, _reply_args())
    assert m["To"] == "bob@y.com" and m["Subject"] == "Re: plan"


@pytest.mark.parametrize("subject,expected", [
    ("Re : plan", "Re : plan"),
    ("re:plan", "re:plan"),
    ("Repas", "Re: Repas"),
])
def test_reply_subject_prefix_detection(monkeypatch, tmp_path, subject, expected):
    api = _load("google_api", monkeypatch, tmp_path)
    original = {"labelIds": ["INBOX"], "payload": {"headers": [
        {"name": "From", "value": "a@x.com"}, {"name": "Subject", "value": subject}]}}
    assert api._build_reply_message(original, _reply_args())["Subject"] == expected


def test_reply_keeps_the_address_of_a_non_ascii_name_readable(monkeypatch, tmp_path):
    """Only the display name may be encoded; an encoded address reaches nobody."""
    api = _load("google_api", monkeypatch, tmp_path)
    original = {"payload": {"headers": [
        {"name": "From", "value": '"Pérez, José" <jose@example.com>, Bob <bob@example.com>'}]}}
    raw = api._build_reply_message(original, _reply_args()).as_bytes()
    to = email.message_from_bytes(raw, policy=email.policy.default)["To"]
    assert [(a.display_name, a.addr_spec) for a in to.addresses] == [
        ("Pérez, José", "jose@example.com"), ("Bob", "bob@example.com")]


def _sent_addresses(raw):
    parsed = email.message_from_bytes(base64.urlsafe_b64decode(raw), policy=email.policy.default)
    return {h: [(a.display_name, a.addr_spec) for a in parsed[h].addresses] for h in ("To", "Cc", "From") if parsed[h]}


@pytest.fixture(params=["gws", "python"])
def gmail(request, monkeypatch, tmp_path):
    """The Gmail commands over both backends, with the sent messages recorded."""
    api = _load("google_api", monkeypatch, tmp_path)
    box = types.SimpleNamespace(api=api, original={}, sent=[])

    def call(path, params=None, body=None):
        if path[-1] == "get":
            return box.original
        box.sent.append(body["raw"])
        return {"id": "S", "threadId": "T"}

    class _Service:
        def users(self):
            return self

        messages = users

        def get(self, **_kw):
            return types.SimpleNamespace(execute=lambda: call(["get"]))

        def send(self, userId, body):
            return types.SimpleNamespace(execute=lambda: call(["send"], body=body))

    monkeypatch.setattr(api, "_gws_binary", lambda: "gws" if request.param == "gws" else None)
    monkeypatch.setattr(api, "_run_gws", call)
    monkeypatch.setattr(api, "build_service", lambda *_a: _Service())
    return box


@pytest.mark.parametrize("labels,headers,expected", [
    (["INBOX"], {"From": "alice@corp.com", "To": "me@x.com"}, "alice@corp.com"),
    (["INBOX"], {"From": "alice@corp.com", "To": "me@x.com", "Reply-To": "other@elsewhere.net"}, "other@elsewhere.net"),
    (["SENT"], {"From": "me@x.com", "To": "bob@y.com", "Reply-To": "me@x.com"}, "bob@y.com"),
])
def test_gmail_get_shows_who_the_reply_is_sent_to(gmail, capsys, labels, headers, expected):
    """The skill confirms recipients before sending, so they must be visible beforehand."""
    gmail.original = {"id": "M", "threadId": "T", "labelIds": labels, "payload": {
        "headers": [{"name": k, "value": v} for k, v in headers.items()]}}
    gmail.api.gmail_get(types.SimpleNamespace(message_id="M"))
    shown = json.loads(capsys.readouterr().out)["replyRecipients"]
    gmail.api.gmail_reply(_reply_args(message_id="M"))
    reported = json.loads(capsys.readouterr().out)["to"]
    assert shown == reported == expected
    assert [addr for _, addr in _sent_addresses(gmail.sent[0])["To"]] == [expected]


def _send_args(**kw):
    return types.SimpleNamespace(**{"to": "a@x.com", "cc": "", "from_header": "", "subject": "s", "body": "b",
                                    "html": False, "thread_id": "", **kw})


def test_send_encodes_only_the_names_of_non_ascii_recipients(gmail):
    gmail.api.gmail_send(_send_args(to="José <jose@example.com>, bob@example.com", cc="Zoé <zoe@exämple.com>",
                                    from_header="Équipe <team@example.com>"))
    assert _sent_addresses(gmail.sent[0]) == {
        "To": [("José", "jose@example.com"), ("", "bob@example.com")],
        "Cc": [("Zoé", "zoe@xn--exmple-cua.com")],
        "From": [("Équipe", "team@example.com")],
    }


@pytest.mark.parametrize("to", ["José", "josé@example.com"])
def test_send_refuses_an_address_it_cannot_encode(gmail, capsys, to):
    with pytest.raises(SystemExit) as exc:
        gmail.api.gmail_send(_send_args(to=to))
    assert exc.value.code == 1 and not gmail.sent
    assert "cannot use address" in capsys.readouterr().err
