"""Google Chat per-user OAuth token files: one file per address, existing names kept."""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig


def test_users_differing_only_in_replaced_characters_keep_separate_tokens(tmp_path, monkeypatch):
    """One user's sign-in must not become another's: addresses that the
    file-name cleaning maps to the same text still get their own token
    file and their own pending sign-in file."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from plugins.platforms.google_chat import oauth

    oauth._write_private_json(oauth._token_path("o_brien@x.io"), {"refresh_token": "tok-TEST"})
    oauth._save_pending_auth(state="s", code_verifier="v", email="o_brien@x.io")

    # The apostrophe, plus and space forms all clean to ``o_brien@x.io``.
    others = ("o'brien@x.io", "o+brien@x.io", "o brien@x.io")
    for other in others:
        assert not oauth._token_path(other).exists(), other
        assert not oauth._pending_auth_path(other).exists(), other
        assert oauth._token_path(other).parent == tmp_path / "google_chat_user_tokens"
    assert len({oauth._token_path(a) for a in others}) == 3


def test_existing_token_file_names_are_kept(tmp_path, monkeypatch):
    """Plain addresses (any letter case) and the ``users/<id>`` name that
    ``/setup-files`` stores under keep the file they already have."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from plugins.platforms.google_chat.oauth import _token_path

    tokens = tmp_path / "google_chat_user_tokens"
    assert _token_path("Ramon.Lopez-1@NTTData.com") == tokens / "ramon.lopez-1@nttdata.com.json"
    assert _token_path("o_brien@x.io") == tokens / "o_brien@x.io.json"
    assert _token_path("users/1234567890") == tokens / "users_1234567890.json"


ADDRESS = "user+tag@x.io"


@pytest.fixture
def chat(tmp_path, monkeypatch):
    """An adapter with a shared legacy token loaded, driven by real inbound messages. Only
    Google is replaced: sign-in, token loading, uploads and remote revocation."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from plugins.platforms.google_chat import oauth
    from plugins.platforms.google_chat.adapter import GoogleChatAdapter

    adapter = GoogleChatAdapter(PlatformConfig(enabled=True, extra={"project_id": "p"}))
    adapter.replies, adapter.uploads = [], []
    adapter._create_message = AsyncMock(side_effect=lambda _chat, body: adapter.replies.append(body["text"]))
    adapter._consume_typing_card_with_text = AsyncMock()
    adapter.handle_message = AsyncMock()
    adapter.set_authorization_check(lambda *_a, **_k: True)

    def _service(creds):
        api = MagicMock()
        api.media.return_value.upload.side_effect = lambda **_k: adapter.uploads.append(creds.owner) or MagicMock(
            execute=lambda: {"attachmentDataRef": {"resourceName": "r"}})
        api.spaces.return_value.messages.return_value.create.return_value.execute.return_value = {"name": "m"}
        return api

    def _load(email=None):
        path = oauth._token_path(email)
        return MagicMock(valid=True, owner=json.loads(path.read_text())["owner"]) if path.exists() else None

    def _exchange(_code, email=None):
        oauth._write_private_json(oauth._token_path(email), {"owner": "new sign-in"})

    monkeypatch.setattr(oauth, "build_user_chat_service", _service)
    monkeypatch.setattr(oauth, "load_user_credentials", _load)
    monkeypatch.setattr(oauth, "exchange_auth_code", _exchange)
    monkeypatch.setattr(oauth, "_ensure_deps", lambda: None)
    monkeypatch.setattr("google.oauth2.credentials.Credentials.from_authorized_user_file",
                        lambda *_a, **_k: MagicMock(expired=False, token="tok-TEST"))
    monkeypatch.setattr("urllib.request.urlopen", MagicMock())
    monkeypatch.setattr("plugins.platforms.google_chat.adapter.MediaFileUpload", MagicMock())
    adapter._user_credentials = MagicMock(valid=True, owner="legacy")
    adapter._user_chat_api = _service(adapter._user_credentials)
    report = tmp_path / "report.pdf"
    report.write_bytes(b"%PDF")

    async def say(text, email=ADDRESS):
        space = {"name": "spaces/S", "spaceType": "DIRECT_MESSAGE"}
        await adapter._dispatch_message(
            {"name": "spaces/S/messages/M", "text": text, "space": space,
             "sender": {"name": "users/1", "email": email, "type": "HUMAN"}}, {"space": space})
        return adapter.replies[-1] if adapter.replies else ""

    async def send_file():
        return (await adapter.send_document("spaces/S", str(report))).success

    adapter.say, adapter.send_file = say, send_file
    return adapter


def _saved(tmp_path, name):
    path = tmp_path / "google_chat_user_tokens" / f"{name}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"owner": name}))
    return path


@pytest.mark.asyncio
async def test_older_token_asks_for_a_sign_in_that_then_works(chat, tmp_path):
    """The address's token file from before the digest may be someone else's: no upload under
    the shared identity, and signing in from chat makes the next file upload as the user."""
    older = _saved(tmp_path, "user_tag@x.io")
    await chat.say("send me the report")

    assert await chat.send_file() is False
    assert "/setup-files" in chat.replies[-1]
    assert chat.uploads == []
    assert chat._user_chat_api is not None

    await chat.say("/setup-files CODE")
    assert await chat.send_file() is True
    # Also after a gateway restart, when only the files are left.
    chat._user_chat_api_by_email.clear()
    chat._user_creds_by_email.clear()
    assert await chat.send_file() is True
    assert chat.uploads == ["new sign-in", "new sign-in"]
    assert json.loads(older.read_text()) == {"owner": "user_tag@x.io"}


@pytest.mark.asyncio
@pytest.mark.parametrize("email", ["plain@x.io", ADDRESS])
async def test_address_without_an_older_token_keeps_the_shared_fallback(chat, email):
    await chat.say("send me the report", email)
    assert await chat.send_file() is True
    assert chat.uploads == ["legacy"]


@pytest.mark.asyncio
@pytest.mark.parametrize("signed_in", [False, True])
async def test_revoke_says_when_an_older_token_is_left(chat, tmp_path, signed_in):
    older = _saved(tmp_path, "user_tag@x.io")
    if signed_in:
        await chat.say("/setup-files CODE")

    reply = await chat.say("/setup-files revoke")

    assert "✅" not in reply
    assert "google_chat_user_tokens/user_tag@x.io.json" in reply
    assert str(older) not in reply
    assert [p.name for p in older.parent.iterdir()] == [older.name]


@pytest.mark.asyncio
async def test_revoke_still_reaches_an_earlier_sign_in_from_chat(chat, tmp_path):
    """Before, ``/setup-files`` stored every sender's token under ``users/<id>``."""
    earlier = _saved(tmp_path, "users_1")
    reply = await chat.say("/setup-files revoke")
    assert not earlier.exists()
    assert "Token revoked with Google." in reply and "✅" in reply


def test_command_line_revoke_names_the_older_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from plugins.platforms.google_chat import oauth

    older = _saved(tmp_path, "user_tag@x.io")
    monkeypatch.setattr("sys.argv", ["oauth", "--revoke", "--email", ADDRESS])
    oauth.main()
    assert "google_chat_user_tokens/user_tag@x.io.json" in capsys.readouterr().out
    assert older.exists()

    monkeypatch.setattr("sys.argv", ["oauth", "--revoke", "--email", "other+tag@x.io"])
    oauth.main()
    assert capsys.readouterr().out == "No token to revoke.\n"
