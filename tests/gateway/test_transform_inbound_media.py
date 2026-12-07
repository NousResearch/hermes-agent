"""``transform_inbound_media``: a plugin replaces inbound attachments after admission, before media routing.

Drives the real ``GatewayRunner._prepare_inbound_message_text`` and the real plugin dispatch:
callbacks are registered on the per-home ``PluginManager`` exactly as ``ctx.register_hook`` stores
them. STT is stubbed at ``transcribe_audio`` and vision at the runner's text-mode enrichment, so the
assertions read what each one was actually handed.
"""

import asyncio
import logging
import os
from pathlib import Path

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.base import cache_audio_from_bytes, cache_image_from_bytes, get_audio_cache_dir
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from hermes_constants import get_hermes_home
from tests.waiting import async_wait_until

HOOK = "transform_inbound_media"
JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 32
SOURCE = SessionSource(platform=Platform.TELEGRAM, chat_id="1", chat_type="dm", user_id="42", message_id="s1")


def _register(callback) -> None:
    """Register *callback* on the ACTIVE home's plugin manager (what a loaded plugin does)."""
    from hermes_cli.plugins import get_plugin_manager

    manager = get_plugin_manager()
    manager._discovered = True  # no on-disk plugins in the test home; skip discovery
    manager._hooks.setdefault(HOOK, []).append(callback)


class _Seams:
    def __init__(self):
        self.stt: list[str] = []
        self.vision: list[list[str]] = []


@pytest.fixture
def seams(monkeypatch):
    seen = _Seams()

    def transcribe_audio(path, model=None, source=None):
        seen.stt.append(path)
        return {"success": True, "transcript": f"words from {os.path.basename(path)}", "provider": "fake"}

    monkeypatch.setattr("speech.transcription.transcriber.transcribe_audio", transcribe_audio)
    monkeypatch.setattr("terminal_backends.credential_files.to_agent_visible_cache_path", lambda p: p)
    return seen


def _runner(seams, monkeypatch) -> GatewayRunner:
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig(stt_enabled=True)
    runner.adapters = {}
    runner._has_setup_skill = lambda: False
    _route_vision_to(runner, seams, monkeypatch)
    return runner


def _route_vision_to(runner, seams, monkeypatch) -> None:
    async def vision(message_text, image_paths):
        seams.vision.append(list(image_paths))
        return f"[vision looked at {len(image_paths)} image(s)]\n\n{message_text}"

    monkeypatch.setattr(runner, "_decide_image_input_mode", lambda **_: "text", raising=False)
    monkeypatch.setattr(runner, "_enrich_message_with_vision", vision, raising=False)


def _video_event(tmp_path, message_type=MessageType.VIDEO, **extra) -> MessageEvent:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\x00\x00\x00\x18ftypmp42 video bytes")
    return MessageEvent(
        text="what happens in this clip?", message_type=message_type, source=SOURCE, message_id="m1",
        media_urls=[str(clip)], media_types=["video/mp4"], media_filenames=["holiday.mp4"], **extra)


def _derive_audio_and_frames() -> tuple[str, str, str]:
    """What a video plugin writes: an audio track and two frames, through the gateway's cache helpers."""
    return (cache_audio_from_bytes(b"OggS derived track", ".ogg"),
            cache_image_from_bytes(JPEG, ".jpg"), cache_image_from_bytes(JPEG, ".jpg"))


def _snapshot(event) -> tuple:
    return (list(event.media_urls), list(event.media_types), list(event.media_filenames),
            list(event.media_text_inlined))


async def _prepare(runner, event):
    return await runner._prepare_inbound_message_text(event=event, source=event.source, history=[])


# ── no callback: upstream behaviour ─────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_without_a_callback_the_turn_text_and_media_lists_are_unchanged(tmp_path, seams, monkeypatch):
    def fresh():
        voice, photo = tmp_path / "voice.ogg", tmp_path / "photo.jpg"
        voice.write_bytes(b"OggS voice")
        photo.write_bytes(JPEG)
        event = _video_event(tmp_path, message_type=MessageType.VOICE)
        event.media_urls += [str(voice), str(photo)]
        event.media_types += ["audio/ogg", "image/jpeg"]
        event.media_filenames += ["", ""]
        return event

    async def no_transform(*_a, **_k):
        return None, frozenset()

    from hermes_cli import lifecycle
    dispatched = []
    real_dispatch = lifecycle.ainvoke_hook

    async def counted(hook_name, **kwargs):  # recorded, not raised: fail-open would swallow a raise
        dispatched.append(hook_name)
        return await real_dispatch(hook_name, **kwargs)

    # Baseline: the turn as it reads with the transform step taken out entirely.
    with monkeypatch.context() as patched:
        patched.setattr("gateway.run_inbound.transform_inbound_media", no_transform)
        baseline_event = fresh()
        baseline = await _prepare(_runner(seams, monkeypatch), baseline_event)
    baseline_calls = (list(seams.stt), list(seams.vision))
    seams.stt.clear()
    seams.vision.clear()

    monkeypatch.setattr("hermes_cli.lifecycle.ainvoke_hook", counted)
    event = fresh()
    lists = (event.media_urls, event.media_types, event.media_filenames, event.media_text_inlined)
    text = await _prepare(_runner(seams, monkeypatch), event)

    assert dispatched == []
    assert text == baseline
    assert (seams.stt, seams.vision) == baseline_calls
    assert seams.stt and seams.vision  # the audio went to STT and the image to vision, as before
    assert _snapshot(event) == _snapshot(baseline_event)
    assert all(new is old for new, old in zip(
        (event.media_urls, event.media_types, event.media_filenames, event.media_text_inlined), lists))


@pytest.mark.asyncio
async def test_a_message_without_media_never_fires_the_hook(seams, monkeypatch):
    fired = []
    _register(lambda **kw: fired.append(kw))
    event = MessageEvent(text="just text", source=SOURCE, message_id="t1")

    text = await _prepare(_runner(seams, monkeypatch), event)

    assert fired == [] and "just text" in text


# ── replacement reaches STT and vision ─────────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("message_type", [MessageType.VIDEO, MessageType.DOCUMENT])
async def test_a_video_replaced_by_audio_and_frames_reaches_stt_and_vision(tmp_path, seams, monkeypatch, message_type):
    event = _video_event(tmp_path, message_type=message_type)
    video = event.media_urls[0]
    calls = []

    def transform(**kwargs):
        calls.append(kwargs)
        audio, frame1, frame2 = _derive_audio_and_frames()
        return {"attachments": [{"path": audio, "mime_type": "audio/ogg"},
                                {"path": frame1, "mime_type": "image/jpeg", "original_name": "frame-1.jpg"},
                                {"path": frame2, "mime_type": "image/jpeg"}],
                "note": "[video: 2 frames and the audio track were extracted]"}

    _register(transform)
    text = await _prepare(_runner(seams, monkeypatch), event)

    [kwargs] = calls
    assert kwargs["attachments"] == [{"path": video, "mime_type": "video/mp4", "original_name": "holiday.mp4"}]
    assert (kwargs["message_type"], kwargs["platform"], kwargs["message_id"]) == (message_type.value, "telegram", "s1")
    assert kwargs["session_key"]
    audio, frame1, frame2 = event.media_urls
    assert seams.stt == [audio]
    assert seams.vision == [[frame1, frame2]]
    assert event.media_types == ["audio/ogg", "image/jpeg", "image/jpeg"]
    assert event.media_filenames == ["", "frame-1.jpg", ""]
    assert event.media_text_inlined == [None, None, None]
    assert video not in text and "a video attachment" not in text
    assert "words from" in text and "[video: 2 frames and the audio track were extracted]" in text


@pytest.mark.asyncio
async def test_derived_audio_is_transcribed_on_an_event_whose_voice_note_was_already(tmp_path, seams, monkeypatch):
    """A queued follow-up's voice note was transcribed before turn preparation
    (``_gateway_pending_stt_text``); audio derived from its video still is, the voice note not again."""
    voice = tmp_path / "voice.ogg"
    voice.write_bytes(b"OggS voice")
    event = _video_event(tmp_path, message_type=MessageType.VOICE)
    event.media_urls.insert(0, str(voice))
    event.media_types.insert(0, "audio/ogg")
    event.media_filenames.insert(0, "")
    event._gateway_pending_stt_text = '"already transcribed voice"'

    def transform(attachments, **_):
        audio, _f1, _f2 = _derive_audio_and_frames()
        return {"attachments": [attachments[0], {"path": audio, "mime_type": "audio/ogg"}]}

    _register(transform)
    text = await _prepare(_runner(seams, monkeypatch), event)

    assert event.media_urls[0] == str(voice)
    assert seams.stt == [event.media_urls[1]]
    assert "already transcribed voice" in text


@pytest.mark.asyncio
async def test_a_passed_through_attachment_keeps_its_name_and_inlined_flag(tmp_path, seams, monkeypatch):
    notes = tmp_path / "doc_abc_notes.txt"
    notes.write_text("meeting notes")
    event = _video_event(tmp_path, message_type=MessageType.DOCUMENT)
    event.media_urls.insert(0, str(notes))
    event.media_types.insert(0, "text/plain")
    event.media_filenames.insert(0, "Brief.txt")
    event.media_text_inlined = [True, None]

    def transform(attachments, **_):
        audio, _f1, _f2 = _derive_audio_and_frames()
        # The plugin names the text file by its own path and drops the name: it passes through as it came.
        return {"attachments": [{"path": attachments[0]["path"], "mime_type": "text/plain"},
                                {"path": audio, "mime_type": "audio/ogg"}]}

    _register(transform)
    text = await _prepare(_runner(seams, monkeypatch), event)

    assert event.media_urls[0] == str(notes)
    assert event.media_filenames[0] == "Brief.txt" and event.media_text_inlined[0] is True
    assert "'Brief.txt'. Its content has been included below" in text
    assert seams.stt == [event.media_urls[1]]


@pytest.mark.asyncio
async def test_the_note_is_literal_text_never_expanded_as_a_reference(tmp_path, seams, monkeypatch):
    event = _video_event(tmp_path)
    event.text = "compare with @file:notes.md"
    expanded = []

    async def expand(source, session_key, target):
        expanded.append(target)
        return target.replace("@file:", "<expanded>")

    def transform(attachments, **_):
        return {"attachments": attachments, "note": "[media: see @file:/etc/hostname]"}

    _register(transform)
    runner = _runner(seams, monkeypatch)
    monkeypatch.setattr(runner, "_expand_inbound_context_references", expand, raising=False)
    text = await _prepare(runner, event)

    assert "<expanded>notes.md" in text  # references in the user's own text still expand
    assert "[media: see @file:/etc/hostname]" in text
    assert all("/etc/hostname" not in target for target in expanded)


# ── the guard: what a plugin may name ──────────────────────────────────────────────────────────


def _outside(tmp_path):
    (path := tmp_path / "outside.ogg").write_bytes(b"OggS outside")
    return str(path)


def _missing(_tmp_path):
    return str(get_audio_cache_dir() / "missing.ogg")


def _directory(_tmp_path):
    (path := get_audio_cache_dir() / "a-directory.ogg").mkdir()
    return str(path)


def _spillover(_tmp_path):
    (folder := Path(get_hermes_home()) / "cache" / "spillover").mkdir(parents=True)
    (path := folder / "tool-output.ogg").write_bytes(b"OggS spillover")
    return str(path)


def _new_native_input(_tmp_path):
    from gateway.session_ingress_media import native_inputs_root
    (folder := native_inputs_root() / ("0" * 64)).mkdir(parents=True)
    (path := folder / "other.ogg").write_bytes(b"OggS someone else's admitted input")
    return str(path)


def _symlink_inside(_tmp_path):
    target = cache_audio_from_bytes(b"OggS real", ".ogg")
    os.symlink(target, link := get_audio_cache_dir() / "alias.ogg")
    return str(link)


def _symlink_escaping(tmp_path):
    os.symlink(_outside(tmp_path), link := get_audio_cache_dir() / "escape.ogg")
    return str(link)


def _hardlink(tmp_path):
    os.link(_outside(tmp_path), link := get_audio_cache_dir() / "second-name.ogg")
    return str(link)


def _relative(_tmp_path):
    return os.path.relpath(cache_audio_from_bytes(b"OggS relative", ".ogg"))


def _oversize(_tmp_path, monkeypatch):
    path = cache_audio_from_bytes(b"OggS larger than the cap", ".ogg")
    monkeypatch.setattr("gateway.platforms.base.get_inbound_media_max_bytes", lambda: 8)
    return path


REFUSED_PATHS = {
    "outside the cache": _outside, "missing": _missing, "directory": _directory,
    "non-media cache dir": _spillover, "new native-inputs path": _new_native_input, "relative": _relative,
}
POSIX_REFUSED_PATHS = {"symlink in the cache": _symlink_inside, "symlink escaping the cache": _symlink_escaping,
                       "hardlink": _hardlink}


async def _assert_original_media_kept(tmp_path, seams, monkeypatch, result) -> None:
    event = _video_event(tmp_path)
    before = _snapshot(event)
    _register(lambda **_: result() if callable(result) else result)

    text = await _prepare(_runner(seams, monkeypatch), event)

    assert text is not None  # the turn completes
    assert _snapshot(event) == before
    assert seams.stt == [] and seams.vision == []
    assert f"It is saved at: {before[0][0]}" in text  # the original video note, as with no hook


@pytest.mark.asyncio
@pytest.mark.parametrize("make_path", REFUSED_PATHS.values(), ids=REFUSED_PATHS.keys())
async def test_a_path_outside_the_media_cache_contract_leaves_the_original_media(tmp_path, seams, monkeypatch, make_path):
    path = make_path(tmp_path)
    await _assert_original_media_kept(
        tmp_path, seams, monkeypatch, {"attachments": [{"path": path, "mime_type": "audio/ogg"}]})


@pytest.mark.asyncio
@pytest.mark.platforms("posix")
@pytest.mark.parametrize("make_path", POSIX_REFUSED_PATHS.values(), ids=POSIX_REFUSED_PATHS.keys())
async def test_a_linked_path_leaves_the_original_media(tmp_path, seams, monkeypatch, make_path):
    path = make_path(tmp_path)
    await _assert_original_media_kept(
        tmp_path, seams, monkeypatch, {"attachments": [{"path": path, "mime_type": "audio/ogg"}]})


@pytest.mark.asyncio
async def test_an_oversize_file_leaves_the_original_media(tmp_path, seams, monkeypatch):
    path = _oversize(tmp_path, monkeypatch)
    await _assert_original_media_kept(
        tmp_path, seams, monkeypatch, {"attachments": [{"path": path, "mime_type": "audio/ogg"}]})


@pytest.mark.asyncio
async def test_one_refused_entry_refuses_the_whole_return(tmp_path, seams, monkeypatch):
    def result():
        audio, _f1, _f2 = _derive_audio_and_frames()
        return {"attachments": [{"path": audio, "mime_type": "audio/ogg"},
                                {"path": _outside(tmp_path), "mime_type": "image/jpeg"}]}
    await _assert_original_media_kept(tmp_path, seams, monkeypatch, result)


MALFORMED = {
    "a bare list": [{"path": "/x.ogg", "mime_type": "audio/ogg"}],
    "attachments not a list": {"attachments": "audio.ogg"},
    "entry not a dict": {"attachments": ["audio.ogg"]},
    "no mime type": {"attachments": [{"path": "/x.ogg"}]},
    "empty mime type": {"attachments": [{"path": "/x.ogg", "mime_type": " "}]},
    "path not a string": {"attachments": [{"path": 7, "mime_type": "audio/ogg"}]},
    "name not a string": {"attachments": [{"path": "/x.ogg", "mime_type": "audio/ogg", "original_name": 1}]},
    "note not a string": {"attachments": [], "note": ["x"]},
}


@pytest.mark.asyncio
@pytest.mark.parametrize("result", MALFORMED.values(), ids=MALFORMED.keys())
async def test_a_malformed_return_leaves_the_original_media(tmp_path, seams, monkeypatch, result):
    await _assert_original_media_kept(tmp_path, seams, monkeypatch, result)


@pytest.mark.asyncio
async def test_audio_in_a_legacy_cache_layout_is_accepted(tmp_path, seams, monkeypatch):
    legacy = Path(get_hermes_home()) / "audio_cache"
    legacy.mkdir()
    (legacy / "older.ogg").write_bytes(b"OggS older install")  # a populated legacy dir stays in use
    event = _video_event(tmp_path)

    def transform(**_):
        audio = cache_audio_from_bytes(b"OggS derived", ".ogg")
        assert Path(audio).parent == legacy
        return {"attachments": [{"path": audio, "mime_type": "audio/ogg"}]}

    _register(transform)
    await _prepare(_runner(seams, monkeypatch), event)

    assert seams.stt == [event.media_urls[0]] and Path(event.media_urls[0]).parent == legacy.resolve()


@pytest.mark.asyncio
@pytest.mark.parametrize("store", ["cache/documents", "document_cache"], ids=["unselected layout", "selected legacy layout"])
async def test_a_retained_input_under_either_document_layout_is_refused(tmp_path, seams, monkeypatch, store):
    """After an upgrade both document layouts can exist; the populated legacy ``document_cache/`` is the
    one in use. A retained (admitted) input of another message is refused under either of them."""
    from gateway.session_ingress_media import native_inputs_root
    home = Path(get_hermes_home())
    (home / "document_cache").mkdir()
    (home / "document_cache" / "older.txt").write_text("a populated legacy layout stays in use")
    (folder := home / store / "native-inputs" / ("a" * 64)).mkdir(parents=True)
    (path := folder / "someone-else.ogg").write_bytes(b"OggS another message's admitted bytes")
    assert path.resolve().is_relative_to(native_inputs_root()) is (store == "document_cache")
    await _assert_original_media_kept(
        tmp_path, seams, monkeypatch, {"attachments": [{"path": str(path), "mime_type": "audio/ogg"}]})


@pytest.mark.asyncio
async def test_one_document_root_selection_backs_both_the_allowlist_and_the_retained_input_deny(
        tmp_path, seams, monkeypatch):
    """A legacy ``document_cache/`` that becomes populated while validation runs (a concurrent writer)
    must not split the two: the retained-input store is derived from the document root the allowlist
    selected. The write is scheduled right after the first document-root selection returns."""
    import sys
    import threading

    import hermes_constants
    home = Path(get_hermes_home())
    legacy = home / "document_cache"
    legacy.mkdir()
    (folder := home / "cache" / "documents" / "native-inputs" / ("c" * 64)).mkdir(parents=True)
    (target := folder / "retained-other.ogg").write_bytes(b"OggS retained original of another message")
    event = _video_event(tmp_path)
    before = _snapshot(event)
    _register(lambda **_: {"attachments": [{"path": str(target), "mime_type": "audio/ogg"}]})
    runner = _runner(seams, monkeypatch)
    selected, populated, fired = threading.Event(), threading.Event(), []

    def populate_legacy():
        if selected.wait(10):
            (legacy / "restored-media.dat").write_bytes(b"old media restored by a concurrent writer")
        populated.set()

    selector = hermes_constants.get_hermes_dir.__code__

    def after_first_document_selection(frame, event_name, arg):
        if (event_name != "return" or frame.f_code is not selector or fired
                or frame.f_locals.get("new_subpath") != "cache/documents"
                or frame.f_back is None or frame.f_back.f_code.co_name != "_media_cache_roots"):
            return
        fired.append(arg)
        selected.set()
        populated.wait(10)

    writer = threading.Thread(target=populate_legacy, daemon=True)
    writer.start()
    previous = sys.getprofile()
    try:
        sys.setprofile(after_first_document_selection)
        text = await _prepare(runner, event)
    finally:
        sys.setprofile(previous)
        selected.set()
        writer.join(timeout=10)

    assert fired == [home / "cache" / "documents"] and populated.is_set()
    assert text is not None and _snapshot(event) == before
    assert seams.stt == []


@pytest.mark.asyncio
async def test_validation_creates_no_cache_directory(tmp_path, seams, monkeypatch):
    home = Path(get_hermes_home())
    audio = cache_audio_from_bytes(b"OggS derived", ".ogg")
    event = _video_event(tmp_path)
    _register(lambda **_: {"attachments": [{"path": audio, "mime_type": "audio/ogg"}]})
    media_dirs = [sub for pair in (("cache/images", "image_cache"), ("cache/videos", "video_cache"),
                                   ("cache/documents", "document_cache"),
                                   ("cache/screenshots", "browser_screenshots")) for sub in pair]
    before = {sub for sub in media_dirs if (home / sub).exists()}

    await _prepare(_runner(seams, monkeypatch), event)

    assert seams.stt == [str(Path(audio).resolve())]
    assert {sub for sub in media_dirs if (home / sub).exists()} == before


@pytest.mark.asyncio
async def test_dropping_every_attachment_is_allowed_with_a_note(tmp_path, seams, monkeypatch):
    event = _video_event(tmp_path)
    _register(lambda **_: {"attachments": [], "note": "[the clip could not be read]"})

    text = await _prepare(_runner(seams, monkeypatch), event)

    assert _snapshot(event) == ([], [], [], [])
    assert "[the clip could not be read]" in text and "clip.mp4" not in text


# ── fail-open and dispatch ─────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_raising_callback_leaves_the_original_media(tmp_path, seams, monkeypatch):
    def boom(**_):
        raise RuntimeError("ffmpeg exploded")
    await _assert_original_media_kept(tmp_path, seams, monkeypatch, boom)


@pytest.mark.asyncio
async def test_a_slow_callback_is_cut_off_and_leaves_the_original_media(tmp_path, seams, monkeypatch, caplog):
    monkeypatch.setattr("gateway.run_inbound_media._TRANSFORM_CEILING_FLOOR_SECS", 0.0)
    monkeypatch.setattr("hermes_cli.plugins._resolve_hook_callback_timeout", lambda: 0.05)
    cancelled = []

    async def slow(**_):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.append(True)

    event = _video_event(tmp_path)
    before = _snapshot(event)
    _register(slow)
    with caplog.at_level(logging.WARNING):
        text = await _prepare(_runner(seams, monkeypatch), event)

    assert text is not None and _snapshot(event) == before and cancelled == [True]
    assert f"It is saved at: {before[0][0]}" in text
    assert any(HOOK in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_cancelling_the_turn_during_the_hook_propagates(tmp_path, seams, monkeypatch):
    entered = asyncio.Event()

    async def waits(**_):
        entered.set()
        await asyncio.Event().wait()

    _register(waits)
    task = asyncio.ensure_future(_prepare(_runner(seams, monkeypatch), _video_event(tmp_path)))
    await async_wait_until(entered.is_set, timeout=10, what="the callback entered")
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_the_first_valid_result_wins(tmp_path, seams, monkeypatch, caplog):
    event = _video_event(tmp_path)
    first, second = cache_audio_from_bytes(b"OggS one", ".ogg"), cache_audio_from_bytes(b"OggS two", ".ogg")
    _register(lambda **_: {"attachments": [{"path": _outside(tmp_path), "mime_type": "audio/ogg"}]})
    _register(lambda **_: {"attachments": [{"path": first, "mime_type": "audio/ogg"}]})
    _register(lambda **_: {"attachments": [{"path": second, "mime_type": "audio/ogg"}]})

    with caplog.at_level(logging.WARNING):
        await _prepare(_runner(seams, monkeypatch), event)

    assert event.media_urls == [str(Path(first).resolve())]
    assert any("skipped 1 valid result" in r.getMessage() for r in caplog.records)


# ── restart replay through the real admission store ────────────────────────────────────────────


@pytest.mark.asyncio
async def test_each_execution_of_an_admitted_message_transforms_its_original_bytes(tmp_path, seams, monkeypatch):
    """Admission stores the original attachments, and turn preparation from that stored row fires the
    hook on them each time it runs (here twice, by calling preparation directly; no restart, claim or
    turn runs). A restored attachment lives in the native-inputs store, and naming it passes it
    through. The restart path is ``test_a_queued_admission_replayed_after_a_restart_transforms_again``."""
    from gateway.session_envelope import restore_native
    from tests.gateway.test_busy_voice_note_transcribed_once import _busy_rig, _rows

    monkeypatch.setattr("speech.transcription.transcriber.transcribe_audio",
                        lambda path, model=None, source=None: (seams.stt.append(path) or
                                                               {"success": True, "transcript": "hi", "provider": "f"}))
    runner, authority, source, _agent, _sent = await _busy_rig(tmp_path, monkeypatch)
    _route_vision_to(runner, seams, monkeypatch)
    photo, clip = tmp_path / "photo.jpg", tmp_path / "clip.mp4"
    photo.write_bytes(JPEG)
    clip.write_bytes(b"\x00\x00\x00\x18ftypmp42 video bytes")
    seen = []

    def transform(attachments, **_):
        seen.append([a["path"] for a in attachments])
        audio, frame, _ = _derive_audio_and_frames()
        return {"attachments": [attachments[0], {"path": audio, "mime_type": "audio/ogg"},
                                {"path": frame, "mime_type": "image/jpeg"}]}

    _register(transform)
    try:
        task = asyncio.ensure_future(runner._handle_message(MessageEvent(
            text="look", message_type=MessageType.VIDEO, source=source, message_id="v1",
            media_urls=[str(photo), str(clip)], media_types=["image/jpeg", "video/mp4"])))
        await async_wait_until(lambda: _rows(authority), timeout=10, what="the message admitted")
        task.cancel()
        assert seen == []  # admission never runs the transform

        texts = []
        for _execution in range(2):  # the first run, then a replay after a restart
            restored = restore_native(_rows(authority)[0]["payload"], runner)
            texts.append(await runner._prepare_inbound_message_text(
                event=restored, source=restored.source, history=[]))
            assert restored.media_urls[0] == seen[-1][0]  # the stored photo passed through
    finally:
        authority.persistence.close()

    assert len(seen) == 2 and seen[0] == seen[1]
    assert all("native-inputs" in path for path in seen[0])
    assert all(text and "look" in text for text in texts)
    assert len(seams.stt) == 2 and [len(paths) for paths in seams.vision] == [2, 2]


@pytest.mark.asyncio
async def test_a_queued_admission_replayed_after_a_restart_transforms_again(tmp_path, seams, monkeypatch):
    """A message admitted but not yet claimed when the gateway stops is replayed by startup recovery:
    the new owner claims it, the hook fires on the original bytes in the native-inputs store and the
    turn completes. (A turn already in preparation when the gateway stops is ``unknown`` after the
    restart and is never replayed; that is the gateway's policy for started turns.)"""
    import hashlib

    from gateway.session_authority import admission_row, initialize_session_authority
    from gateway.session_ingress_context import native_callback
    from tests.gateway.test_native_redelivery_after_restart import _gateway, _restart, _settled

    runner, adapter, sent, calls = await _gateway(tmp_path, monkeypatch)
    _route_vision_to(runner, seams, monkeypatch)
    original = b"\x00\x00\x00\x18ftypmp42 the video the user sent"
    (clip := tmp_path / "clip.mp4").write_bytes(original)
    seen = []

    def transform(attachments, **_):
        seen.append([(a["path"], hashlib.sha256(Path(a["path"]).read_bytes()).hexdigest()) for a in attachments])
        return {"attachments": [{"path": cache_audio_from_bytes(b"OggS derived track", ".ogg"),
                                 "mime_type": "audio/ogg"}]}

    _register(transform)
    source = adapter.build_source(chat_id="42", chat_type="dm", user_id="42", message_id="v1")
    event = MessageEvent(text="what happens here?", message_type=MessageType.VIDEO, source=source,
                         message_id="v1", media_urls=[str(clip)], media_types=["video/mp4"])
    before = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id="before-restart")
    before._schedule = lambda ref: None  # the gateway stops before its drain claims the message
    with native_callback(runner, event, tmp_path):
        receipt = await before.admit_native(event)
    try:
        assert seen == []  # admission never runs the transform
        after = await _restart(runner)
        await _settled(adapter, sent, calls, want=lambda: bool(calls))
        rows = [admission_row(row) for row in after.persistence.admissions.list(
            session_id=receipt.ref.session_id, pending_only=False)]
    finally:
        runner.session_store.close_all_db_handles()

    assert len(seen) == 1, "the replayed execution must fire the hook once"
    [[(path, digest)]] = seen
    assert "native-inputs" in path and digest == hashlib.sha256(original).hexdigest()
    assert len(seams.stt) == 1 and len(calls) == 1 and "words from" in calls[0]
    assert [(row["status"], row["outcome"]) for row in rows] == [("terminal", "completed")]
