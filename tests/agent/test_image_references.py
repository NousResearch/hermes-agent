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

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "other"))
    assert _path_completion_items("@ref:", str(tmp_path), None, True) == []
