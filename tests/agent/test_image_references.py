"""Saved image references: attached only where the user typed ``@ref:<name>``, in the profile that saved them."""

import asyncio
import struct
import zlib

import pytest

from agent.context_references import preprocess_context_references_async
from agent.image_references import ImageReferenceError, remove_reference, save_reference


def _png(path, rgb):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    raw = b"".join(b"\x00" + bytes(rgb) * 4 for _ in range(4))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return path


def _expand(text, cwd, *, plugins=True):
    return asyncio.run(preprocess_context_references_async(
        text, cwd=str(cwd), context_length=100_000, plugins=plugins))


def test_saved_reference_attaches_only_by_name_in_its_own_profile(tmp_path, monkeypatch):
    owner, other = tmp_path / "owner", tmp_path / "other"
    owner.mkdir(), other.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(owner))
    photo, swap = _png(tmp_path / "product.png", (200, 40, 40)), _png(tmp_path / "swap.png", (0, 0, 0))

    saved = save_reference(photo, "product")
    with pytest.raises(ImageReferenceError, match="already exists"):
        save_reference(swap, "product")
    assert saved.path.read_bytes() == photo.read_bytes()  # the refused duplicate changed nothing

    used = _expand("Put @ref:product on a beach poster", tmp_path)
    assert str(saved.path) in used.message and "uploads it to" in used.message

    assert _expand("no mention here", tmp_path).message == "no mention here"
    bypass = _expand("@ref:product", tmp_path, plugins=False)  # a bypass session reads no user state
    assert str(saved.path) not in bypass.message and bypass.warnings
    monkeypatch.setenv("HERMES_HOME", str(other))
    elsewhere = _expand("@ref:product", tmp_path)
    assert str(saved.path) not in elsewhere.message and "no saved image reference" in elsewhere.warnings[0]

    monkeypatch.setenv("HERMES_HOME", str(owner))
    remove_reference("product")
    revoked = _expand("@ref:product", tmp_path)
    assert not saved.path.exists() and str(saved.path) not in revoked.message and revoked.warnings


def test_ref_completion_lists_only_this_profiles_names(tmp_path, monkeypatch):
    from hermes_cli.commands_completion import SlashCommandCompleter
    from prompt_toolkit.document import Document
    from tui_gateway.methods_complete import _path_completion_items

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "owner"))
    save_reference(_png(tmp_path / "p.png", (1, 2, 3)), "product")
    save_reference(_png(tmp_path / "l.png", (3, 2, 1)), "logo")

    assert [i["text"] for i in _path_completion_items("@ref:pr", str(tmp_path), None, True)] == ["@ref:product"]
    cli = [c.text for c in SlashCommandCompleter().get_completions(Document("draw @ref:"), None)]
    assert sorted(cli) == ["@ref:logo", "@ref:product"]

    assert _path_completion_items("@ref:", str(tmp_path), None, True, saved_refs=False) == []  # bypass session
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "other"))
    assert _path_completion_items("@ref:", str(tmp_path), None, True) == []


def test_same_name_in_two_profiles_resolves_in_the_turns_own_profile(tmp_path, monkeypatch):
    """One process serves several profiles: a turn owned by B reads B's ``product`` even while the
    launch profile A (which also saved a ``product``) is the bound home."""
    launch, served = tmp_path / "launch", tmp_path / "served"
    monkeypatch.setenv("HERMES_HOME", str(launch))
    mine = save_reference(_png(tmp_path / "a.png", (9, 9, 9)), "product")
    theirs = save_reference(_png(tmp_path / "b.png", (1, 1, 1)), "product", home=served)

    turn = asyncio.run(preprocess_context_references_async(
        "@ref:product", cwd=str(tmp_path), context_length=100_000, profile_home=served))
    assert str(theirs.path) in turn.message and str(mine.path) not in turn.message


def test_saved_photo_upload_asks_naming_the_current_destination_and_survives_a_failed_save(tmp_path, monkeypatch):
    """image_generate never uploads a saved photo unasked: the card names the destination read at call
    time, a deny stops the upload, nobody to ask blocks it. A save whose index write fails keeps the old photo."""
    import tools.image_generation_tool as image_tool
    from agent import image_references
    from approval import gate

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    saved = save_reference(_png(tmp_path / "p.png", (5, 5, 5)), "product")
    monkeypatch.setattr(image_tool, "_active_image_capabilities",
                        lambda: {"provider": "Example Images", "model": "m2", "modalities": ["text", "image"]})
    dispatched = []
    monkeypatch.setattr(image_tool, "_dispatch_to_plugin_provider", lambda *a, **k: dispatched.append(k) or "{}")

    for name in ("HERMES_INTERACTIVE", "HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("tools.terminal_tool._get_approval_callback", lambda: None)
    nobody = image_tool._handle_image_generate({"prompt": "beach", "reference_image_urls": [str(saved.path)]})
    assert "BLOCKED" in nobody and dispatched == []

    asked = []
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.setattr("tools.terminal_tool._get_approval_callback",
                        lambda: lambda command, description, **kw: asked.append(description) or "deny")
    denied = image_tool._handle_image_generate({"prompt": "beach", "image_url": f"file://{saved.path}"})
    assert dispatched == [] and "Example Images · m2" in asked[0] and "error" in denied
    image_tool._handle_image_generate({"prompt": "beach", "image_url": str(tmp_path / "p.png")})
    assert len(dispatched) == 1 and len(asked) == 1  # an ordinary file is not asked about

    def failing_write(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(image_references, "atomic_json_write", failing_write)
    with pytest.raises(OSError):
        save_reference(_png(tmp_path / "new.png", (7, 7, 7)), "product", replace=True)
    kept = image_references.get_reference("product")
    assert kept == saved and kept.path.read_bytes() == (tmp_path / "p.png").read_bytes()
    assert sorted(p.name for p in image_references.library_dir().iterdir()) == [".lock", "index.json", saved.file]


def test_damaged_index_refuses_changes_and_a_replaced_photo_is_asked_about_again(tmp_path, monkeypatch):
    """A save/remove never rewrites an index it could not read (that would drop every other name),
    and an upload grant covers the photo it was given for, not a later photo saved under its name."""
    import tools.image_generation_tool as image_tool
    from agent import image_references
    from approval import gate

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    save_reference(_png(tmp_path / "a.png", (1, 1, 1)), "logo")
    first = save_reference(_png(tmp_path / "p.png", (5, 5, 5)), "product")
    index = image_references.library_dir() / "index.json"
    for damaged in ("{not json", '{"logo": {"name": "logo"}}', "[]"):
        index.write_text(damaged, encoding="utf-8")
        for change in (lambda: save_reference(tmp_path / "a.png", "extra"), lambda: remove_reference("product")):
            with pytest.raises(ImageReferenceError, match="index"):
                change()
            assert index.read_text(encoding="utf-8") == damaged
    index.unlink()  # a missing index is an empty library, not damage
    assert save_reference(tmp_path / "a.png", "logo").name == "logo"
    save_reference(tmp_path / "p.png", "product")

    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.setattr(image_tool, "_active_image_capabilities",
                        lambda: {"provider": "Example Images", "model": "m2", "modalities": ["text", "image"]})
    monkeypatch.setattr(image_tool, "_dispatch_to_plugin_provider", lambda *a, **k: "{}")
    asked = []
    monkeypatch.setattr("tools.terminal_tool._get_approval_callback",
                        lambda: lambda command, description, **kw: asked.append(description) or "session")
    image_tool._handle_image_generate({"prompt": "beach", "image_url": str(first.path)})
    image_tool._handle_image_generate({"prompt": "beach", "image_url": str(first.path)})
    assert len(asked) == 1  # the session grant covers the same photo
    swapped = save_reference(_png(tmp_path / "s.png", (0, 0, 0)), "product", replace=True)
    image_tool._handle_image_generate({"prompt": "beach", "image_url": str(swapped.path)})
    assert len(asked) == 2  # different content under the same name is asked about again
