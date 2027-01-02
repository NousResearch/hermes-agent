"""Turns rebuilt from the session DB re-attach the newest retained user images (agent/image_replay.py)."""

import json
from pathlib import Path

import pytest

from agent.image_routing import build_native_content_parts
from session_rules.turns import _durable_content
from agent.turn_context import build_api_messages
from gateway.session_ingress_media import capture_native_media
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108020000009077"
    "53de0000000c4944415408d763f8cfc0f00f00050201ff2ecf3ca10000000049454e44ae426082")


class _Agent:
    api_mode = "chat_completions"
    provider, model = "custom", "fake-vision"
    base_url = ""
    ephemeral_system_prompt = None
    _compression_warning = None
    _current_turn_timestamp = 10_000.0

    @staticmethod
    def _copy_reasoning_content_for_api(_source, _target):
        return None

    @staticmethod
    def _should_sanitize_tool_calls():
        return False


def _config(**vision):
    from hermes_constants import get_hermes_home  # sandboxed per test by conftest
    cfg = {"agent": {"image_input_mode": vision.pop("mode", "native")}, "vision": vision}
    (get_hermes_home() / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")  # JSON is valid YAML


def _live_turn(tmp_path, name, text, data=_PNG):
    """A native user turn exactly as the CLI/gateway/API server build it: bytes retained under
    native-inputs, then ``build_native_content_parts`` on the retained path."""
    staged = tmp_path / name
    staged.write_bytes(data)
    path = capture_native_media([staged])[0]["path"]
    parts, skipped = build_native_content_parts(text, [path])
    assert not skipped
    return {"role": "user", "content": parts}, Path(path)


def _rebuilt_request(tmp_path, live_turns):
    """Persist ``live_turns`` through the DB projection, reload as the API server does, send a follow-up."""
    db = storage_handle(tmp_path)
    seed_session(db, "s", "api_server")
    for i, turn in enumerate(live_turns):
        seed_messages(db, "s", {"role": "user", "content": _durable_content(turn["content"]), "timestamp": 1000.0 + 2 * i})
        seed_messages(db, "s", {"role": "assistant", "content": f"reply {i}", "timestamp": 1001.0 + 2 * i})
    history = conversation(db, "s") + [{"role": "user", "content": "and the expiry date?"}]
    request, _ = build_api_messages(
        _Agent(), history, current_turn_user_idx=len(history) - 1,
        ext_prefetch_cache="", plugin_user_context="", active_system_prompt="")
    return [m for m in request if m["role"] == "user"]


def test_docker_image_hint_on_live_and_rebuilt_requests(tmp_path, monkeypatch):
    _config()
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    live, path = _live_turn(tmp_path, "label.png", "Read this")
    from terminal_backends.credential_files import get_cache_directory_mounts

    mounts = {Path(m["host_path"]).resolve(): m["container_path"] for m in get_cache_directory_mounts()}
    expected = f"{mounts[path.parents[2]]}/native-inputs/{path.parent.name}/{path.name}"
    request, _ = build_api_messages(
        _Agent(), [live], current_turn_user_idx=0,
        ext_prefetch_cache="", plugin_user_context="", active_system_prompt="")
    sent = request[0]["content"]
    assert sent[0]["text"] == f"Read this\n\n[Image attached at: {expected}]"
    assert sent[1] == live["content"][1]
    assert f"[Image attached at: {path}]" in _durable_content(live["content"])
    assert _rebuilt_request(tmp_path, [live])[0]["content"] == sent


def test_docker_image_first_replay_with_appended_context(tmp_path, monkeypatch):
    from agent.turn_context import _append_multimodal_context

    _config()
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    live, path = _live_turn(tmp_path, "label.png", "Read this")
    live["content"].reverse()  # API callers can put the image before its caption.
    _append_multimodal_context(_Agent(), live, "", "plugin hook context", preflight_compressed=False)
    request, _ = build_api_messages(
        _Agent(), [live], current_turn_user_idx=0,
        ext_prefetch_cache="", plugin_user_context="", active_system_prompt="")
    hint = request[0]["content"][1]["text"]
    assert str(path) not in hint and path.name in hint
    rebuilt = _rebuilt_request(tmp_path, [live])[0]["content"]
    assert rebuilt[0] == live["content"][0]
    assert rebuilt[1]["text"].startswith(hint)
    assert rebuilt[1]["text"].endswith("plugin hook context")


def test_unmounted_image_hint_keeps_pixels_and_caption_without_replay(tmp_path, monkeypatch):
    from tools import terminal_tool

    _config(replay_recent_images=0)
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setattr(terminal_tool, "_docker_session_isolation_enabled", lambda: True)
    caption = "Explain [Image attached at: /example.png]"
    live, path = _live_turn(tmp_path, "label.png", caption)
    request, _ = build_api_messages(
        _Agent(), [live], current_turn_user_idx=0,
        ext_prefetch_cache="", plugin_user_context="", active_system_prompt="")
    sent = request[0]["content"]
    assert sent[0]["text"] == f"{caption}\n\n[Image attached; file unavailable in this sandbox]"
    assert sent[1] == live["content"][1]
    assert str(path) in live["content"][0]["text"]


def _mounted(path):
    from terminal_backends.credential_files import get_cache_directory_mounts

    mounts = {Path(m["host_path"]).resolve(): m["container_path"] for m in get_cache_directory_mounts()}
    return f"{mounts[path.parents[2]]}/native-inputs/{path.parent.name}/{path.name}"


def _text(content):
    if isinstance(content, str):
        return content
    return "\n".join(p.get("text", "") for p in content if isinstance(p, dict))


def test_docker_hint_on_rebuilt_row_without_replayed_image(tmp_path, monkeypatch):
    _config(replay_recent_images=0)
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    live, path = _live_turn(tmp_path, "label.png", "Read this")
    sent = _rebuilt_request(tmp_path, [live])[0]["content"]
    assert isinstance(sent, str)  # replay off leaves the DB row as text
    assert f"[Image attached at: {_mounted(path)}]" in sent
    assert str(path) not in sent


def test_docker_hint_on_every_rebuilt_row_across_the_replay_window(tmp_path, monkeypatch):
    _config()
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    turns = [_live_turn(tmp_path, f"label{i}.png", f"Read {i}", _PNG + bytes([i])) for i in range(6)]
    request = _rebuilt_request(tmp_path, [turn for turn, _ in turns])
    rows = request[:-1]
    # The newest rows are replayed as lists, the older ones stay text: both must use one path form.
    assert any(isinstance(m["content"], list) for m in rows)
    assert any(isinstance(m["content"], str) for m in rows)
    for row, (_, path) in zip(rows, turns):
        text = _text(row["content"])
        assert f"[Image attached at: {_mounted(path)}]" in text
        assert str(path) not in text


def test_unmounted_hint_on_rebuilt_row_without_replayed_image(tmp_path, monkeypatch):
    from tools import terminal_tool

    _config(replay_recent_images=0)
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setattr(terminal_tool, "_docker_session_isolation_enabled", lambda: True)
    live, path = _live_turn(tmp_path, "label.png", "Read this")
    sent = _rebuilt_request(tmp_path, [live])[0]["content"]
    assert "[Image attached; file unavailable in this sandbox]" in sent
    assert str(path) not in sent


def test_typed_look_alike_hints_stay_unchanged_in_rebuilt_rows(tmp_path, monkeypatch):
    _config(replay_recent_images=0)
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    _, path = _live_turn(tmp_path, "label.png", "Read this")
    digest = path.parent.name
    typed = [
        f"see [Image attached at: {path}] inline",                      # mid-line
        f"[Image attached at: /elsewhere/native-inputs/{digest}/{path.name}]",  # another root
        f"[Image attached at: {path.parents[1]}/{digest[:8]}/{path.name}]",     # short digest
        f"[Image attached at: {path.parent}/extra/{path.name}]",        # extra directory
    ]
    turn = {"role": "user", "content": [{"type": "text", "text": "\n".join(typed)}]}
    sent = _rebuilt_request(tmp_path, [turn])[0]["content"]
    assert sent == "\n".join(typed)


def test_replay_window_is_resolved_once_per_turn(tmp_path):
    """Every request of one turn (each tool-loop iteration) sends the same bytes, even if the config
    changes mid-turn; the next turn picks the change up."""
    _config()
    live, _ = _live_turn(tmp_path, "label.png", "What is on this label?")
    db = storage_handle(tmp_path)
    seed_session(db, "s", "api_server")
    seed_messages(db, "s", {"role": "user", "content": _durable_content(live["content"]), "timestamp": 1000.0})
    seed_messages(db, "s", {"role": "assistant", "content": "reply", "timestamp": 1001.0})
    history = conversation(db, "s") + [{"role": "user", "content": "and the expiry date?"}]
    agent = _Agent()

    def first_user_row():
        request, _ = build_api_messages(
            agent, history, current_turn_user_idx=len(history) - 1,
            ext_prefetch_cache="", plugin_user_context="", active_system_prompt="")
        return next(m for m in request if m["role"] == "user")["content"]

    assert first_user_row() == live["content"]
    _config(mode="text")
    assert first_user_row() == live["content"]  # same turn: unchanged wire bytes
    agent._current_turn_timestamp += 60  # next turn
    assert isinstance(first_user_row(), str)


@pytest.mark.parametrize("mode,replayed", [("native", True), ("text", False)])
def test_rebuilt_turn_resends_the_image_byte_identical_only_for_native_input(tmp_path, mode, replayed):
    _config(mode=mode)
    live, _ = _live_turn(tmp_path, "label.png", "What is on this label?")

    users = _rebuilt_request(tmp_path, [live])

    assert users[-1]["content"] == "and the expiry date?"
    if replayed:
        # Same bytes as the request that first sent it: the prompt-cache prefix holds.
        assert users[0]["content"] == live["content"]
    else:
        assert isinstance(users[0]["content"], str) and users[0]["content"].endswith("\n[screenshot]")


def test_replay_window_skips_untrusted_bytes_and_typed_markers(tmp_path):
    _config(replay_recent_images=2)
    oldest, _ = _live_turn(tmp_path, "oldest.png", "first photo")
    older, _ = _live_turn(tmp_path, "older.png", "second photo")
    typed = {"role": "user", "content": "I literally typed\n[screenshot]"}  # no attachment hint: never paired
    changed, changed_path = _live_turn(tmp_path, "changed.png", "third photo", data=_PNG + b"\x00")
    newest, _ = _live_turn(tmp_path, "new.png", "fourth photo")
    changed_path.write_bytes(b"tampered")  # retained bytes no longer match their digest

    users = _rebuilt_request(tmp_path, [oldest, older, typed, changed, newest])

    assert users[4]["content"] == newest["content"]
    assert users[3]["content"].endswith("\n[screenshot]")  # tampered bytes are never replayed
    assert users[2]["content"] == "I literally typed\n[screenshot]"
    # The tampered image still holds its window slot: a swept or changed file never pulls an
    # older image back in (that would rewrite an earlier row of the cached prefix).
    assert users[1]["content"].endswith("\n[screenshot]")
    assert users[0]["content"].endswith("\n[screenshot]")  # outside the 2-image window


def test_replay_keeps_part_order_and_appended_turn_context(tmp_path):
    """Turn-time memory/hook context lands after the image (``_append_multimodal_context``); the
    rebuilt row still carries the image in place (the reload scrubs the memory fence itself)."""
    from agent.turn_context import _append_multimodal_context

    _config()
    live, _ = _live_turn(tmp_path, "label.png", "What is on this label?")
    _append_multimodal_context(_Agent(), live, "recalled memory", "plugin hook context", preflight_compressed=False)
    assert live["content"][-1]["type"] == "text"

    rebuilt = _rebuilt_request(tmp_path, [live])[0]["content"]
    assert rebuilt[:2] == live["content"][:2]
    assert rebuilt[2]["type"] == "text" and rebuilt[2]["text"].endswith("plugin hook context")


@pytest.mark.parametrize("parts", [
    [{"type": "image_url", "image_url": {"url": "IMG"}}, {"type": "text", "text": "what is this?"}],
    [{"type": "text", "text": "what is this?"}, {"type": "image_url", "image_url": {"url": "IMG", "detail": "low"}}],
], ids=["image-first", "detail-low"])
def test_api_server_image_replays_with_its_position_and_detail(tmp_path, parts):
    """API callers send the image first or pick ``detail``; the API ingress (commit + restore) row
    rebuilt from the DB replays the same parts."""
    import base64

    from gateway.session_api_media import commit_api_images, restore_api_images

    _config()
    url = "data:image/png;base64," + base64.b64encode(_PNG).decode()
    parts = [{**p, "image_url": {**p["image_url"], "url": url}} if p["type"] == "image_url" else p for p in parts]
    live = {"role": "user", "content": restore_api_images(parts, commit_api_images(parts))}

    assert _rebuilt_request(tmp_path, [live])[0]["content"] == live["content"]


def test_growing_session_drops_replayed_images_in_sticky_batches(tmp_path):
    """Ten single-image turns, keep=3, one request per turn through ``build_api_messages``: earlier
    rows change at most once per batch of ``keep`` new images, and a dropped image never returns."""
    _config(replay_recent_images=3)
    db = storage_handle(tmp_path)
    seed_session(db, "s", "api_server")
    previous, dropped, rewrites = [], set(), 0
    for n in range(10):
        live, _ = _live_turn(tmp_path, f"p{n}.png", f"photo {n}", data=_PNG + bytes([n]))
        seed_messages(db, "s", {"role": "user", "content": _durable_content(live["content"]), "timestamp": 1000.0 + 2 * n})
        seed_messages(db, "s", {"role": "assistant", "content": f"reply {n}", "timestamp": 1001.0 + 2 * n})
        history = conversation(db, "s") + [{"role": "user", "content": "and now?"}]
        request, _ = build_api_messages(
            _Agent(), history, current_turn_user_idx=len(history) - 1,
            ext_prefetch_cache="", plugin_user_context="", active_system_prompt="")
        rows = [m["content"] for m in request if m["role"] == "user"][:-1]
        rewrites += any(old != new for old, new in zip(previous, rows))
        replayed = {i for i, row in enumerate(rows) if isinstance(row, list)}
        assert not dropped & replayed
        dropped |= set(range(len(rows))) - replayed
        assert len(replayed) >= min(3, len(rows))
        previous = rows
    assert rewrites <= -(-10 // 3)


def test_short_attachment_names_are_usable_and_stable_after_replay(tmp_path):
    import copy
    import sys
    from agent.image_replay import shorten_attachment_notes
    from gateway.session_ingress_media import _short_names, native_inputs_root, restore_native_media
    import hashlib

    _config()
    name = "holiday [1] copy.png" if sys.platform == "win32" else "holiday [1] | copy.png"
    retained = native_inputs_root() / hashlib.sha256(_PNG).hexdigest() / name
    first = retained.parent.parent.parent / "files" / next(_short_names(retained))[0]
    first.parent.mkdir(exist_ok=True)
    first.write_bytes(b"another attachment")
    live, path = _live_turn(tmp_path, name, "read the label")
    assert path == retained
    rebuilt = _rebuilt_request(tmp_path, [live])[0]
    outgoing = copy.deepcopy(live)
    shorten_attachment_notes([outgoing, rebuilt])
    assert outgoing["content"] == rebuilt["content"] and str(path) in str(live)
    hint = outgoing["content"][0]["text"].split("[Image attached at: ")[1].split("]")[0]
    alias = Path(hint)
    assert alias.is_absolute() and alias.read_bytes() == _PNG and alias.suffix == ".png"
    from agent.image_replay import replay_recent_images, native_image_handles
    mixed, _ = build_native_content_parts("compare", [str(path)], ["https://example.org/remote.png"])
    partial = {"role": "user", "content": _durable_content(mixed)}
    assert replay_recent_images([partial], 3) == 1
    shorten_attachment_notes([partial])
    assert partial["content"][-1]["text"] == "[screenshot]"
    assert [ref for _, _, ref in native_image_handles(partial["content"])] == [hint]
    from gateway.session_api_media import restore_api_images
    api = restore_api_images([{"type": "text", "text": "compare"},
                              {"type": "text", "text": "[screenshot]"}, mixed[-1]], [])
    api.extend([{"type": "text", "text": "[screenshot]"},
                {"type": "text", "text": "[Image attached: https://example.org/quoted.png]"}])
    assert [ref for _, _, ref in native_image_handles(api)] == ["https://example.org/remote.png"]
    assert len(alias.stem.split("-")) == 4 and first.read_bytes() == b"another attachment"
    first.unlink()  # an occupied name becoming free must not change a previously published path
    refs = capture_native_media([tmp_path / name])
    assert restore_native_media(refs) == [str(path)]
    note = {"role": "user", "content": f"[If you need a closer look, use vision_analyze with image_url: {path} ~]"}
    shorten_attachment_notes([note])
    assert hint in note["content"]
    authored = f"Please repeat verbatim: saved at: {path}\nRepeat: [User sent a file: {path}]"
    failure = {"role": "user", "content": f"[The user attached an image but it couldn't be analyzed. "
               f"You can try examining it with vision_analyze using image_url: {path}]"}
    shorten_attachment_notes([failure])
    assert hint in failure["content"]
    authored += f"\n```text\n[Image attached at: {path}]\n```\n~~~\n[User sent a file: {path}]\n~~~"
    authored += f"\nRepeat this line verbatim:\n[Image attached at: {path}]"
    plain = {"role": "user", "content": authored}
    shorten_attachment_notes([plain])
    assert plain["content"] == authored
    alias.unlink()
    alias.write_bytes(b"replaced")
    original = copy.deepcopy(live)
    shorten_attachment_notes([original])
    assert original == live
