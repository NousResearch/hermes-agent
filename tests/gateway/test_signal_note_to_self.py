"""signal.note_to_self: YAML -> PlatformConfig.extra -> SignalAdapter -> _handle_envelope (issue #121970).

Also pins the shared boolean-extra parsing for the sibling keys (ignore_stories,
require_mention): same TRUTHY/FALSY vocabulary, quoted "false" reads as off, and
unrecognized tokens fall back to the default with a warning instead of flipping silently.
"""

import logging
from pathlib import Path

import pytest

from gateway.config import Platform, load_gateway_config
from plugins.platforms.signal.adapter import SignalAdapter
from tests._fixtures.hermes_home import HermesHome
from tests.gateway.test_signal import _make_signal_adapter

ACCOUNT = "+155****4567"
GROUP_ID = "abc123=="


@pytest.fixture(autouse=True)
def _signal_env(monkeypatch):
    monkeypatch.setenv("SIGNAL_HTTP_URL", "http://localhost:8080")
    monkeypatch.setenv("SIGNAL_ACCOUNT", ACCOUNT)
    monkeypatch.setenv("SIGNAL_GROUP_ALLOWED_USERS", GROUP_ID)


def _profile_home(tmp_path: Path, name: str, monkeypatch) -> HermesHome:
    """Separate HERMES_HOME profile beside ``tmp_path`` (for the isolation cases)."""
    home = tmp_path / name
    home.mkdir()
    return HermesHome(home, monkeypatch)


def _load_adapter(monkeypatch, home: HermesHome):
    """YAML -> adapter for the wiring cases; authorization affirmed like the runner."""
    monkeypatch.setenv("HERMES_HOME", str(home))
    pc = load_gateway_config().platforms[Platform.SIGNAL]
    adapter = SignalAdapter(pc)
    # Without an affirmative check, attachment collection is skipped for any reason
    # other than the opt-out, so the disabled case proves nothing.
    adapter.set_authorization_check(lambda *args, **kwargs: True)
    captured = []

    async def fake_handle(event):
        captured.append(event)

    adapter.handle_message = fake_handle
    return adapter, captured


def _sync_envelope(ts, sent_message):
    return {
        "envelope": {
            "sourceNumber": ACCOUNT,
            "sourceUuid": "uuid-self",
            "timestamp": ts,
            "syncMessage": {"sentMessage": sent_message},
        }
    }


def _self_sync(ts, text="note to self", attachments=None):
    sent_message = {
        "destinationNumber": ACCOUNT,
        "destination": ACCOUNT,
        "timestamp": ts,
        "message": text,
    }
    if attachments:
        sent_message["attachments"] = attachments
    return _sync_envelope(ts, sent_message)


def _group_sync(ts, group_id=GROUP_ID, text="ping the group", destination=None):
    return _sync_envelope(ts, {
        "destinationNumber": destination,
        "destination": destination,
        "timestamp": ts,
        "message": text,
        "groupInfo": {"groupId": group_id, "type": "DELIVER"},
    })


def _stub_collect(monkeypatch, adapter):
    fetched = []

    async def fake_collect(attachments_data):
        fetched.append(attachments_data)
        return [], []

    monkeypatch.setattr(adapter, "_collect_attachments", fake_collect)
    return fetched


def _signal_config(note_to_self=None):
    cfg = {"signal": {"enabled": True}}
    if note_to_self is not None:
        cfg["signal"]["note_to_self"] = note_to_self
    return cfg


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, True),
        (True, True),
        (False, False),
        ("false", False),
        ("no", False),
    ],
)
def test_yaml_value_reaches_adapter(hermes_home, monkeypatch, value, expected):
    hermes_home.write_config(_signal_config(value))
    adapter, _ = _load_adapter(monkeypatch, hermes_home)
    assert adapter.note_to_self is expected


@pytest.mark.parametrize(
    "key, value, expected",
    [
        ("ignore_stories", "false", False),
        ("ignore_stories", "no", False),
        ("ignore_stories", "true", True),
        ("require_mention", "false", False),
        ("require_mention", "no", False),
        ("require_mention", "true", True),
        ("require_mention", True, True),
        ("require_mention", False, False),
        ("note_to_self", "false", False),
        ("note_to_self", True, True),
        ("note_to_self", False, False),
        ("note_to_self", 0, False),
        ("note_to_self", 1, True),
        ("note_to_self", float("nan"), True),
        ("note_to_self", ["x"], True),
    ],
)
def test_sibling_bool_keys_parse_quoted_tokens(monkeypatch, key, value, expected):
    adapter = _make_signal_adapter(monkeypatch, **{key: value})
    assert getattr(adapter, key) is expected


@pytest.mark.parametrize(
    "key, expected",
    [
        ("ignore_stories", True),
        ("require_mention", False),
        ("note_to_self", True),
    ],
)
def test_unrecognized_bool_token_falls_back_to_default(monkeypatch, key, expected, caplog):
    with caplog.at_level(logging.WARNING, logger="plugins.platforms.signal.adapter"):
        adapter = _make_signal_adapter(monkeypatch, **{key: "flase"})
    assert getattr(adapter, key) is expected
    assert any(
        f"unrecognized {key}=" in record.getMessage() for record in caplog.records
    )


def test_require_mention_typo_falls_back_to_env_default(monkeypatch, caplog):
    monkeypatch.setenv("SIGNAL_REQUIRE_MENTION", "true")
    with caplog.at_level(logging.WARNING, logger="plugins.platforms.signal.adapter"):
        adapter = _make_signal_adapter(monkeypatch, require_mention="flase")
    assert adapter.require_mention is True
    assert "unrecognized require_mention=" in caplog.text


def test_platforms_extra_form_reaches_adapter(hermes_home, monkeypatch):
    hermes_home.write_config({
        "platforms": {"signal": {"enabled": True, "extra": {"note_to_self": False}}}
    })
    adapter, _ = _load_adapter(monkeypatch, hermes_home)
    assert adapter.note_to_self is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "value, expect_collected",
    [(True, True), ("false", False)],
)
async def test_self_chat_attachment_collection_follows_opt_out(
    hermes_home, monkeypatch, value, expect_collected
):
    hermes_home.write_config(_signal_config(value))
    adapter, captured = _load_adapter(monkeypatch, hermes_home)
    fetched = _stub_collect(monkeypatch, adapter)
    await adapter._handle_envelope(
        _self_sync(1000, attachments=[{"id": "att1", "contentType": "image/png"}])
    )
    assert len(captured) == (1 if expect_collected else 0)
    assert len(fetched) == (1 if expect_collected else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("destination", [None, ACCOUNT])
async def test_disabled_still_dispatches_allowed_group(
    hermes_home, monkeypatch, destination
):
    hermes_home.write_config(_signal_config(False))
    adapter, captured = _load_adapter(monkeypatch, hermes_home)
    await adapter._handle_envelope(_group_sync(2000, destination=destination))
    assert len(captured) == 1
    assert captured[0].source.chat_id == f"group:{GROUP_ID}"


@pytest.mark.asyncio
async def test_disabled_still_filters_disallowed_group(hermes_home, monkeypatch):
    hermes_home.write_config(_signal_config(False))
    adapter, captured = _load_adapter(monkeypatch, hermes_home)
    await adapter._handle_envelope(_group_sync(2500, group_id="other=="))
    assert captured == []


@pytest.mark.asyncio
async def test_disabled_still_applies_group_mention_rules(hermes_home, monkeypatch):
    hermes_home.write_config(_signal_config(False))
    adapter, captured = _load_adapter(monkeypatch, hermes_home)
    adapter.require_mention = True
    await adapter._handle_envelope(
        _group_sync(2750, text="unmentioned group message")
    )
    assert captured == []


@pytest.mark.asyncio
async def test_disabled_still_suppresses_group_echo(hermes_home, monkeypatch):
    hermes_home.write_config(_signal_config(False))
    adapter, captured = _load_adapter(monkeypatch, hermes_home)
    adapter._track_sent_timestamp({"timestamp": 3000})
    await adapter._handle_envelope(_group_sync(3000, text="bot's own reply"))
    assert captured == []
    assert 3000 not in adapter._recent_sent_timestamps


@pytest.mark.asyncio
async def test_default_keeps_self_chat(hermes_home, monkeypatch):
    hermes_home.write_config(_signal_config(None))
    adapter, captured = _load_adapter(monkeypatch, hermes_home)
    await adapter._handle_envelope(_self_sync(4000))
    assert len(captured) == 1


@pytest.mark.asyncio
async def test_profile_isolation_a_b_a(tmp_path, monkeypatch):
    a = _profile_home(tmp_path, "a", monkeypatch)
    b = _profile_home(tmp_path, "b", monkeypatch)
    a.write_config(_signal_config(False))
    b.write_config(_signal_config(None))
    results = []
    for i, home in enumerate((a, b, a)):
        adapter, captured = _load_adapter(monkeypatch, home)
        await adapter._handle_envelope(_self_sync(5000 + i))
        results.append((adapter.note_to_self, len(captured)))
    assert results == [(False, 0), (True, 1), (False, 0)]
