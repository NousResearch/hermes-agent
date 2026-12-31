"""A ``/loop`` set with files hands them to every run, for as long as the loop can still fire.

The loop only stored its prompt, so Desktop gave the files back and a photo captioned ``/loop`` lost its photo.
"""
import asyncio
import os
import re
import time
from types import SimpleNamespace

import pytest

from gateway import session_ingress_media as media
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session_command_sink import capture
from gateway.slash_commands_goals import GatewayGoalCommandsMixin
from hermes_cli.goals import manager as goals
from hermes_cli.loops import LoopManager

SID = "sid-files"
PNG = b"\x89PNG\r\n\x1a\n" + b"mockup"


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    (tmp_path / ".hermes").mkdir()
    goals._DB_CACHE.clear()
    monkeypatch.setattr(media, "_last_sweep", {})
    monkeypatch.setattr(media, "_holds", {})
    yield goals._get_session_db()
    goals._DB_CACHE.clear()


class _Runner(GatewayGoalCommandsMixin):
    async def _get_or_create(self, _source):
        return SimpleNamespace(session_id=SID)

    async_session_store = property(lambda self: SimpleNamespace(get_or_create_session=self._get_or_create))

    async def _warm_goals_session_db(self, _what):
        pass

    async def _run_in_executor_with_context(self, fn, *args):
        return fn(*args)

    def _session_key_for_source(self, _source):
        return "k"


def _loop(text, *files, quoted=()):
    event = MessageEvent(text=text, source=SimpleNamespace(platform="telegram", chat_id="1"),
                         message_type=MessageType.DOCUMENT, media_urls=[str(p) for p, _m in files],
                         media_types=[m for _p, m in files], media_origin={str(p): "quoted" for p in quoted})

    async def run():
        with capture() as sink:
            return await _Runner()._handle_loop_command(event), sink.attachments_used
    return asyncio.run(run())


def _sweep_after_two_days(store):
    old = time.time() - 48 * 3600
    for path in media.native_inputs_root().glob("*/*"):
        os.utime(path, (old, old))
    media._holds.clear()  # the in-memory hold ends with the day, or with a gateway restart
    media._last_sweep.clear()
    media.sweep_settled_media(store)


def test_every_run_can_open_the_files_until_the_loop_stops(store, tmp_path):
    shot, spec = tmp_path / "shot.png", tmp_path / "spec.pdf"
    shot.write_bytes(PNG)
    spec.write_bytes(b"%PDF-1.4 spec")
    reply, used = _loop("/loop 5m compare with this", (shot, "image/png"), (spec, "application/pdf"))
    assert used and "the 2 attached files" in reply
    shot.unlink()  # the chat's own download is cleaned up within a day
    spec.unlink()

    for _run in range(2):
        _sweep_after_two_days(store)
        mgr = LoopManager(SID)
        mgr.state.next_due_at = 0
        mgr._save()
        wakeup = mgr.fire_tick()
        image = re.search(r"image_url: (\S+)", wakeup).group(1)
        document = re.search(r"saved at: (\S+spec\.pdf)", wakeup).group(1)
        assert open(image, "rb").read() == PNG and open(document, "rb").read() == b"%PDF-1.4 spec"
        mgr.complete_tick("still different")

    _loop("/loop stop")
    _sweep_after_two_days(store)
    assert not os.path.exists(image) and not os.path.exists(document)


def test_file_references_reach_the_run_and_never_hide_the_arguments(store, tmp_path):
    _reply, used = _loop("/loop @file:/work/notes.md\n@folder:/work/src\n\n5m check the build --until it is green")
    state = LoopManager(SID).state
    assert used and state.interval_seconds == 300 and state.until == "it is green"
    assert state.prompt == "check the build @file:/work/notes.md @folder:/work/src"
    # A prompt that starts with a reference is still the prompt, on one line or several.
    for prompt in ("@file:TODO.md finish the next open item", "@file:TODO.md finish the next item\nthen report"):
        _loop(f"/loop {prompt} --times 2")
        assert LoopManager(SID).state.prompt.split() == prompt.split() and LoopManager(SID).state.times == 2
    # A control word, and a loop over a command no agent reads, leave the file with the user.
    shot = tmp_path / "shot.png"
    shot.write_bytes(PNG)
    assert not _loop("/loop @file:/work/notes.md\n\nstatus", (shot, "image/png"))[1]
    assert not _loop("/loop 10m /recap", (shot, "image/png"))[1]
    assert LoopManager(SID).state.prompt == "/recap" and LoopManager(SID).state.files == []
    # Replying to a photo is not attaching it, even one that could not be downloaded.
    _reply, used = _loop("/loop 5m poll the build", ("https://cdn/x.png", "image/png"), quoted=["https://cdn/x.png"])
    assert not used and LoopManager(SID).state.prompt == "poll the build" and LoopManager(SID).state.files == []
