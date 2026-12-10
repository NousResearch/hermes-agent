"""MEDIA delivery under a multiplexed gateway judges a served profile's paths by THAT profile:
its own ``gateway.strict`` policy (also on the post-stream path, after the turn scope ended) and
only its own cache dirs, never the launch profile's or a sibling profile's."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import gateway.platforms.base as base
from gateway.config import Platform
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from hermes_constants import reset_hermes_home_override, set_hermes_home_override


@pytest.fixture()
def homes(tmp_path, monkeypatch):
    root = tmp_path / "root"
    bot, sib = root / "profiles" / "bot", root / "profiles" / "sib"
    for h in (root, bot, sib):
        for sub in ("cache/images", "cache/audio", "cache/documents/team-media", "logs"):
            (h / sub).mkdir(parents=True, exist_ok=True)
    (bot / "audio_cache").mkdir()
    # launch = root (Troy); static safe roots computed from it
    monkeypatch.setattr(base, "_HERMES_HOME", root)
    monkeypatch.setattr(base, "_HERMES_ROOT", root)
    static = tuple(root / "cache" / d for d in base._MEDIA_DELIVERY_CACHE_SUBDIRS)
    monkeypatch.setattr(base, "MEDIA_DELIVERY_SAFE_ROOTS", static)
    monkeypatch.setattr(base, "_MEDIA_DELIVERY_SAFE_ROOTS_IMPORT_DEFAULT", static)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setenv("HERMES_KANBAN_ATTACHMENTS_ROOT", str(tmp_path / "attachments"))
    monkeypatch.setenv("HERMES_MEDIA_DELIVERY_STRICT", "false")   # launch profile: non-strict
    for var in ("HERMES_MEDIA_ALLOW_DIRS", "HERMES_KANBAN_WORKSPACE", "HERMES_KANBAN_TASK", "HERMES_KANBAN_BOARD"):
        monkeypatch.delenv(var, raising=False)
    (bot / "config.yaml").write_text("gateway:\n  strict: true\n  trust_recent_files: false\n")
    (sib / "config.yaml").write_text("gateway:\n  strict: true\n  trust_recent_files: false\n")
    return SimpleNamespace(root=root, bot=bot, sib=sib)


def _file(p, data=b"x" * 64):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return str(p)


def _as(home):
    class _Ctx:
        def __enter__(self):
            self.tok = set_hermes_home_override(home)

        def __exit__(self, *a):
            reset_hermes_home_override(self.tok)
    return _Ctx()


def _ok(path):
    return base.BasePlatformAdapter.filter_media_delivery_paths([(path, False)]) != []


def test_served_profile_delivers_only_its_own_caches(homes):
    own_doc = _file(homes.bot / "cache/documents/team-media/sheet.pdf")
    own_legacy_tts = _file(homes.bot / "audio_cache/note.mp3")
    sib_img = _file(homes.sib / "cache/images/x.png")
    launch_doc = _file(homes.root / "cache/documents/troy.pdf")
    own_log = _file(homes.bot / "logs/agent.log")
    with _as(homes.bot):
        assert _ok(own_doc)
        assert _ok(own_legacy_tts)          # TTS default dir when the legacy dir is populated
        assert not _ok(sib_img)             # M2: a sibling bot's cache
        assert not _ok(launch_doc)          # M2: the launch profile's (Troy's) cache
        assert not _ok(own_log)             # strict: outside caches


def test_kanban_attachments_stay_deliverable_for_served_profile(homes, tmp_path):
    att = _file(tmp_path / "attachments/t_abc/report.pdf")
    with _as(homes.bot):
        assert _ok(att)


def test_launch_profile_keeps_its_own_caches_not_profiles(homes, monkeypatch):
    monkeypatch.setenv("HERMES_MEDIA_DELIVERY_STRICT", "true")
    monkeypatch.setenv("HERMES_MEDIA_TRUST_RECENT_FILES", "false")
    assert _ok(_file(homes.root / "cache/images/a.png"))
    assert not _ok(_file(homes.bot / "cache/images/b.png"))


def test_served_profile_reads_its_own_strict_flag(homes):
    stray = _file(homes.root / "notes" / "plan.md")
    assert _ok(stray)                        # launch profile: non-strict, not denylisted
    with _as(homes.bot):
        assert not _ok(stray)                # served profile: its own gateway.strict: true


@pytest.mark.asyncio
async def test_post_stream_media_validates_under_routed_profile(homes):
    """M1: the post-stream sender runs after the turn scope was reset; it must enter the routed
    profile's scope, so a strict bot's stray path is dropped and its own cache file is sent."""

    stray = _file(homes.root / "notes" / "plan.pdf")
    own = _file(homes.bot / "cache/documents/team-media/sheet.pdf")
    entered = []

    def scope(source):
        entered.append(source)
        return _as(homes.bot)

    runner = SimpleNamespace(_thread_metadata_for_source=lambda source, anchor=None: {},
                             _reply_anchor_for_event=lambda event: None,
                             _media_delivery_scope_for_source=scope)
    ok = AsyncMock(return_value=SendResult(success=True, message_id="1"))
    adapter = SimpleNamespace(
        name="test", extract_media=base.BasePlatformAdapter.extract_media,
        extract_images=base.BasePlatformAdapter.extract_images,
        extract_local_files=base.BasePlatformAdapter.extract_local_files,
        send_voice=ok, send_document=ok, send_image_file=ok, send_video=ok, send_multiple_images=ok)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="c1", chat_type="dm", thread_id=None)
    event = MessageEvent(text="hi", message_type=MessageType.TEXT, source=source, message_id="m1")

    await GatewayRunner._deliver_media_from_response(runner, f"done\nMEDIA:{stray}\nMEDIA:{own}", event, adapter)

    assert entered == [source]
    sent = " ".join(str(a) for c in ok.await_args_list for a in (*c.args, *c.kwargs.values()))
    assert own in sent
    assert stray not in sent


def test_symlinked_cache_root_in_own_home_is_not_a_pass(homes, tmp_path):
    """A bot that can write its own home must not alias a cache name to a secret-bearing dir."""
    secret = _file(homes.root / "auth.json", b"{}")
    (homes.bot / "image_cache").symlink_to(homes.root)
    elsewhere = tmp_path / "elsewhere"
    _file(elsewhere / "x.png")
    (homes.bot / "cache" / "videos").symlink_to(elsewhere)
    with _as(homes.bot):
        assert not _ok(str(homes.bot / "image_cache" / "auth.json"))
        assert not _ok(secret)
        assert not _ok(str(homes.bot / "cache" / "videos" / "x.png"))


def test_sibling_legacy_cache_and_own_connector_downloads(homes):
    (homes.sib / "audio_cache").mkdir()
    sib_tts = _file(homes.sib / "audio_cache/n.mp3")
    own_dl = _file(homes.bot / base.CONNECTOR_DOWNLOADS_SUBDIR / "f.pdf")
    with _as(homes.bot):
        assert not _ok(sib_tts)
        assert _ok(own_dl)


def test_embedder_added_safe_root_stays_global_but_launch_defaults_do_not(homes, monkeypatch, tmp_path):
    extra = tmp_path / "shared"
    shared = _file(extra / "s.png")
    monkeypatch.setattr(base, "MEDIA_DELIVERY_SAFE_ROOTS", (*base.MEDIA_DELIVERY_SAFE_ROOTS, extra))
    launch_img = _file(homes.root / "cache/images/l.png")
    with _as(homes.bot):
        assert _ok(shared)
        assert not _ok(launch_img)


def test_override_equal_to_launch_home_is_the_launch_profile(homes, monkeypatch):
    monkeypatch.setenv("HERMES_MEDIA_DELIVERY_STRICT", "true")
    monkeypatch.setenv("HERMES_MEDIA_TRUST_RECENT_FILES", "false")
    img = _file(homes.root / "cache/images/l.png")
    with _as(homes.root / "profiles" / ".."):
        assert _ok(img)
