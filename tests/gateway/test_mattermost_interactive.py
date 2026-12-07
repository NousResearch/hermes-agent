"""Unit tests for the Mattermost interactive layer.

Covers the pure payload/gating helpers behind the native button cards (exec approvals, model
picker, clarify), the slash-confirm card, and the slash-bridge autocomplete registration.
Listener-level behaviour (an aiohttp callback receiving taps) is exercised in the acceptance
run against a live server, not here.

The adapter lives in a plugin module, so it is loaded by path rather than imported as a package.
"""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

_ADAPTER_PATH = Path(__file__).resolve().parents[2] / "plugins" / "platforms" / "mattermost" / "adapter.py"


def _load_adapter():
    spec = importlib.util.spec_from_file_location("mm_adapter_under_test", _ADAPTER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mm = _load_adapter()


@pytest.fixture()
def adapter(monkeypatch):
    """An adapter instance with hermetic config lookup.

    ``_extra_or_secret`` is replaced with a plain dict lookup so the gating tests assert the
    gating logic itself, not the platform-config resolution (covered by its own tests upstream).
    """
    monkeypatch.setattr(
        mm, "_extra_or_secret",
        lambda extra, key, env_name, default="", **_: extra.get(key, default),
    )
    inst = mm.MattermostAdapter.__new__(mm.MattermostAdapter)
    inst._bot_username = "jarvis"
    inst._bot_user_id = "bot-user-id"
    inst._cb_host, inst._cb_port, inst._cb_secret = "127.0.0.1", 18766, "test-secret"
    inst.config = SimpleNamespace(extra={})
    return inst


# --- payload helpers -------------------------------------------------------

def test_with_mentions_disabled_merges_existing_props():
    payload = mm._with_mentions_disabled({"props": {"attachments": []}})
    assert payload["props"] == {"attachments": [], "disable_mentions": True}


def test_with_mentions_disabled_creates_props_when_absent():
    assert mm._with_mentions_disabled({})["props"] == {"disable_mentions": True}


def test_channel_id_set_parses_csv_and_list():
    assert mm._channel_id_set(" a , b ,, c ") == {"a", "b", "c"}
    assert mm._channel_id_set(["x", " y "]) == {"x", "y"}
    assert mm._channel_id_set("") == set()


def test_update_response_uses_native_update_and_strips_buttons():
    resp = mm.MattermostAdapter._mm_update_response("✅ Approved")
    assert resp == {"update": {"message": "✅ Approved", "props": {}}}


def test_error_response_uses_error_message():
    resp = mm.MattermostAdapter._mm_error_response("⌛ expired")
    assert resp == {"error": {"message": "⌛ expired"}}


def test_picker_action_id_is_alphanumeric_and_context_carries_routing(adapter):
    action = adapter._picker_action("Approve Once", "sc", "once")
    assert action["id"].isalnum(), "Mattermost's do-action route matches [A-Za-z0-9]+ only"
    assert action["type"] == "button"
    assert action["integration"]["context"] == {"pk": "sc", "v": "once"}
    assert action["integration"]["url"].endswith("/mm-callback/test-secret")


def test_picker_action_truncates_long_labels(adapter):
    action = adapter._picker_action("x" * 500, "cl", 1)
    assert len(action["name"]) <= 100


# --- channel gating -------------------------------------------------------

def test_gating_drops_ambient_channel_chatter(adapter):
    assert adapter._apply_channel_gating("chan", "hello there") is None


def test_gating_strips_mention(adapter):
    assert adapter._apply_channel_gating("chan", "@jarvis what time is it") == "what time is it"


def test_gating_strips_id_form_mention(adapter):
    assert adapter._apply_channel_gating("chan", "@bot-user-id /status") == "/status"


def test_gating_accepts_slash_command_without_mention(adapter):
    # Slash-bridge posts arrive exactly as typed, with no @mention to satisfy the gate.
    assert adapter._apply_channel_gating("chan", "/model") == "/model"
    assert adapter._apply_channel_gating("chan", "/model deepseek-flash") == "/model deepseek-flash"


def test_gating_still_drops_unknown_slash_names(adapter):
    assert adapter._apply_channel_gating("chan", "/definitely-not-a-command") is None


def test_gating_allowed_channels_is_a_whitelist(adapter, monkeypatch):
    monkeypatch.setattr(
        mm, "_extra_or_secret",
        lambda extra, key, env_name, default="", **_: {"allowed_channels": "other"}.get(key, default),
    )
    assert adapter._apply_channel_gating("chan", "/model") is None
    assert adapter._apply_channel_gating("other", "/model") == "/model"


def test_gating_free_response_channel_skips_mention(adapter, monkeypatch):
    monkeypatch.setattr(
        mm, "_extra_or_secret",
        lambda extra, key, env_name, default="", **_: {"free_response_channels": "chan"}.get(key, default),
    )
    assert adapter._apply_channel_gating("chan", "ambient chatter") == "ambient chatter"


def test_gating_require_mention_false_accepts_plain_text(adapter, monkeypatch):
    monkeypatch.setattr(
        mm, "_extra_or_secret",
        lambda extra, key, env_name, default="", **_: {"require_mention": "false"}.get(key, default),
    )
    assert adapter._apply_channel_gating("chan", "hello") == "hello"


# --- slash-command recognition -------------------------------------------

@pytest.mark.parametrize("text", ["/model", "/MODEL", "/model deepseek-flash", "/reset", "/help skills"])
def test_slash_command_recognition_accepts_registered_names(text):
    assert mm._is_registered_slash_command(text) is True


@pytest.mark.parametrize("text", ["hello", "/", "", "see /model in the docs", "/not-a-real-command"])
def test_slash_command_recognition_rejects_other_text(text):
    assert mm._is_registered_slash_command(text) is False
