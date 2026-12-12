"""The Matrix plugin's client-API usage is verified against REAL mautrix (t_5c67e78f).

The bare-mention resolver shipped calling ``client.joined_members()`` — an API that does not
exist in mautrix 0.21.2 (the fleet's pin). The ``hasattr`` gate made the dead call skip
silently and CI stayed green because the test stubs mirrored the same fictional surface.
This file pins two properties against the installed ``mautrix.client.Client``:

* surface guard — every client method the plugin calls directly must exist on the real class
  (names reached via ``getattr`` probes and documented fallback arms are exempt);
* real data path — a genuine ``Client`` with a stubbed HTTPAPI layer drives the mention
  resolver, the member-count fallback, and the echo-guard membership fetch.

Tests are sync (``asyncio.run``) so venvs without pytest-asyncio still run them; the
real-mautrix cases skip cleanly wherever mautrix is not installed.
"""

import asyncio
import importlib
import logging
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

_REAL_VERSION_RE = re.compile(r"^\d+\.\d+")
_CLIENT_CALL_RE = re.compile(r"\b(?:self\._client|client)\.([a-z_]+)\(")
# Names whose call site is a tail arm of an explicit fallback chain: the read-receipt path
# tries set_fully_read_marker first (present in every supported mautrix), so the tail arm
# existing or not is by design, unlike a feature gated on one wrong method name.
OPTIONAL_ARMS = frozenset({"set_read_markers"})


def _real_client_class():
    """The installed mautrix.client.Client, skipping when absent or faked in sys.modules."""
    mautrix = pytest.importorskip("mautrix")
    if not _REAL_VERSION_RE.match(str(getattr(mautrix, "__version__", ""))):
        pytest.skip("mautrix in sys.modules is not the real package (no version)")
    return pytest.importorskip("mautrix.client").Client


def _real_client(Client, mxid, joined):
    """A genuine Client whose HTTPAPI layer is replaced by a recorder of GET /joined_members."""
    calls = []

    async def request(method, path, *args, **kwargs):
        calls.append(str(path))
        return {"joined": {mx: {} for mx in joined}}

    api = SimpleNamespace(request=request, log=logging.getLogger("t5c67e78f-fake-api"),
                          base_url="https://matrix.example.org", token="syt_test")
    return Client(mxid=mxid, api=api), calls


def _matrix_adapter(client, mxid="@bot:example.org"):
    from gateway.config import PlatformConfig
    from plugins.platforms.matrix.adapter import MatrixAdapter

    adapter = MatrixAdapter(PlatformConfig(
        enabled=True, token="syt_test_token",
        extra={"homeserver": "https://matrix.example.org", "user_id": mxid}))
    adapter._user_id = mxid
    adapter._client = client
    return adapter


def test_client_methods_the_plugin_calls_exist_on_real_mautrix():
    """Direct ``client.method(` calls in the Matrix plugin must exist on the installed Client.

    On the pre-fix tree this scans up ``self._client.joined_members``/``client.joined_members``
    — not present on mautrix 0.21.2 — which is the RED proof that the shipped resolver was a
    broken client surface, not merely a behavioural gap.
    """
    Client = _real_client_class()
    mods, scanned = [], []
    for name in ("adapter", "echo_guard", "mautrix_compat"):
        try:
            mods.append(importlib.import_module(f"plugins.platforms.matrix.{name}"))
        except ModuleNotFoundError:
            continue
    for mod in mods:
        scanned.append(mod.__name__)
        text = Path(mod.__file__).read_text(encoding="utf-8-sig")
        called = {m for m in _CLIENT_CALL_RE.findall(text) if m not in OPTIONAL_ARMS}
        missing = sorted(n for n in called if not hasattr(Client, n))
        assert not missing, f"{mod.__name__} calls client.{missing[0]}() but mautrix Client has no such method"
    assert len(scanned) >= 2


def test_real_client_shape_resolves_bare_mention():
    """Real Client returns dict[UserID, Member]; the resolver must consume it into m.mentions + pill."""
    Client = _real_client_class()
    client, calls = _real_client(Client, "@bot:example.org", ["@bot:example.org", "@evan:example.org"])
    adapter = _matrix_adapter(client)
    text = "@evan — ready."
    content = adapter._build_text_message_content(text)
    assert "m.mentions" not in content  # the builder only knows full MXIDs
    asyncio.run(adapter._resolve_bare_mentions("!room:example.org", content, text))
    assert len(calls) == 1  # the real API was actually attempted
    assert content["m.mentions"]["user_ids"] == ["@evan:example.org"]
    assert "https://matrix.to/#/@evan:example.org" in content["body"]


def test_real_client_member_count_falls_back_to_api():
    """With no usable state_store, _get_room_member_count must reach get_joined_members."""
    Client = _real_client_class()
    client, calls = _real_client(Client, "@bot:example.org", ["@bot:example.org", "@evan:example.org"])
    assert client.state_store is None  # store branch is skipped; the direct API is the path
    adapter = _matrix_adapter(client)
    assert asyncio.run(adapter._get_room_member_count("!room:example.org")) == 2
    assert len(calls) == 1


def test_real_client_echo_guard_membership_uses_api():
    """echo_guard._room_members must fetch membership through the real client, not silently fail open."""
    from plugins.platforms.matrix import echo_guard

    Client = _real_client_class()
    client, calls = _real_client(Client, "@bot:example.org", ["@bot:example.org", "@evan:example.org"])
    fake_adapter = SimpleNamespace(_client=client, _echo_guard_membership={}, _room_identity_ttl_seconds=60.0)
    members = asyncio.run(echo_guard._room_members(fake_adapter, "!room:example.org"))
    assert len(calls) == 1
    assert members == frozenset({"@bot:example.org", "@evan:example.org"})


def test_legacy_joined_members_double_still_resolves():
    """Compat pin: the documented fallback arm (joined_members() -> .members mapping) keeps resolving."""
    from gateway.config import PlatformConfig
    from plugins.platforms.matrix.adapter import MatrixAdapter

    class _LegacyClient:
        mxid = "@bot:example.org"

        async def joined_members(self, room_id):
            return SimpleNamespace(members={"@evan:example.org": None})

    adapter = MatrixAdapter(PlatformConfig(
        enabled=True, token="syt_test_token",
        extra={"homeserver": "https://matrix.example.org", "user_id": "@bot:example.org"}))
    adapter._user_id = "@bot:example.org"
    adapter._client = _LegacyClient()
    content = adapter._build_text_message_content("@evan ping")
    asyncio.run(adapter._resolve_bare_mentions("!room:example.org", content, "@evan ping"))
    assert content["m.mentions"]["user_ids"] == ["@evan:example.org"]
