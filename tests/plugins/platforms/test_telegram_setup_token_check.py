"""Telegram setup asks Telegram about a pasted token before saving it, over real HTTP."""

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import hermes_cli.setup as setup_mod
from hermes_constants import get_hermes_home
from plugins.platforms.telegram.setup_wizard import interactive_setup

GOOD, BAD = "123456789:" + "G" * 35, "123456789:" + "B" * 35


@pytest.fixture
def bot_api():
    """A stand-in Bot API server that knows one token."""
    bot = {"id": 1, "is_bot": True, "first_name": "Ada", "username": "ada_bot", "can_read_all_group_messages": False}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            ok = self.path == f"/bot{GOOD}/getMe"
            body = json.dumps({"ok": True, "result": bot} if ok else {"ok": False, "description": "Unauthorized"}).encode()
            self.send_response(200 if ok else 401)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield bot, server
    server.shutdown()
    server.server_close()


@pytest.fixture
def wizard(bot_api, monkeypatch, capsys, caplog):
    """Runs setup with the pasted tokens; returns (saved token, everything printed and logged)."""
    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{bot_api[1].server_port}"
    (home / "config.yaml").write_text(json.dumps(
        {"platforms": {"telegram": {"enabled": True, "extra": {"base_url": url}}}}), encoding="utf-8")
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    caplog.set_level(logging.DEBUG)

    def run(*tokens, keep=False):
        pasted, saved = iter(tokens), {}
        monkeypatch.setattr(setup_mod, "get_env_value", saved.get)
        monkeypatch.setattr(setup_mod, "save_env_value", saved.__setitem__)
        monkeypatch.setattr(setup_mod, "prompt", lambda question, default=None, password=False: next(pasted, "")
                            if password else ("2" if question.startswith("Choice") else ""))
        # Setup's full-screen menu hides what was printed before it, so the question must carry the reason.
        monkeypatch.setattr(setup_mod, "prompt_yes_no", lambda question, default=True, description="":
                            keep if "rejected" in description else pytest.fail(f"no reason shown with: {question}"))
        interactive_setup()
        output = capsys.readouterr().out + caplog.text
        assert not any(token in output for token in (GOOD, BAD))
        return saved.get("TELEGRAM_BOT_TOKEN"), output

    return run


def test_rejected_token_is_asked_again_and_the_working_bot_is_named(wizard, bot_api):
    saved, output = wizard(BAD, GOOD)
    assert saved == GOOD
    assert "rejected" in output and "Ada (@ada_bot)" in output and "/setprivacy" in output

    bot_api[0]["can_read_all_group_messages"] = True
    saved, output = wizard(GOOD)
    assert saved == GOOD and "/setprivacy" not in output


def test_rejected_token_is_saved_only_when_the_user_keeps_it(wizard):
    assert wizard(BAD)[0] is None
    assert wizard(BAD, keep=True)[0] == BAD


def test_token_is_saved_with_a_note_when_telegram_cannot_be_reached(wizard, bot_api):
    bot_api[1].shutdown()
    bot_api[1].server_close()
    saved, output = wizard(BAD)
    assert saved == BAD
    assert "Could not check the token" in output and "rejected" not in output
