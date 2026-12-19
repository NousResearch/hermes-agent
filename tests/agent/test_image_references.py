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


def _route_to_example_provider(monkeypatch, image_tool, sent):
    """Configure a stand-in image provider "Example Images · m2" that records what it would send."""
    class Example:
        name, display_name = "example", "Example Images"
        def default_model(self): return "m2"
        def capabilities(self): return {"modalities": ["text", "image"], "max_reference_images": 4}
        def generate(self, **kwargs): return sent.append(kwargs) or {"success": True}
    monkeypatch.setattr(image_tool, "_plugin_provider_name", lambda: "example")
    monkeypatch.setattr(image_tool, "_get_plugin_provider", lambda name, force=False: Example())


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
    assert str(saved.path) in used.message and "asks the user first, naming that provider" in used.message
    # The note names no provider: a Krea model with no Krea gateway is sent to FAL, so only the
    # approval (asked at the route that sends) can name the destination.
    (owner / "config.yaml").write_text("image_gen:\n  model: krea-2-medium\n", encoding="utf-8")
    krea = _expand("@ref:product", tmp_path)
    assert str(saved.path) in krea.message and "Krea" not in krea.message and "FAL" not in krea.message
    (owner / "config.yaml").unlink()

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
    dispatched = []
    _route_to_example_provider(monkeypatch, image_tool, dispatched)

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


def test_another_profiles_saved_photo_is_refused_by_path_on_every_route(tmp_path, monkeypatch):
    """A saved photo belongs to its profile: another profile's image_generate refuses its library file
    by path (plain or file://) without asking, both ways round; an ordinary copy still sends unasked."""
    import shutil
    import tools.image_generation_tool as image_tool
    from approval import gate

    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    for name in ("HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / ".hermes"
    named = root / "profiles" / "other"
    named.mkdir(parents=True)
    for home in (root, named):
        (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    photo = _png(tmp_path / "p.png", (9, 9, 9))
    owned = {home: save_reference(photo, "product", home=home) for home in (root, named)}
    dispatched, asked = [], []
    _route_to_example_provider(monkeypatch, image_tool, dispatched)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.setattr("tools.terminal_tool._get_approval_callback",
                        lambda: lambda command, description, **kw: asked.append(description) or "once")
    for me, them in ((root, named), (named, root)):
        monkeypatch.setenv("HERMES_HOME", str(me))
        for source in (str(owned[them].path), f"file://{owned[them].path}"):
            refused = image_tool._handle_image_generate({"prompt": "beach", "reference_image_urls": [source]})
            assert "BLOCKED" in refused and "cannot send it" in refused
        assert dispatched == [] and asked == []
    copy = shutil.copy(owned[root].path, tmp_path / "copy.png")  # out of the library: an ordinary photo
    image_tool._handle_image_generate({"prompt": "beach", "image_url": str(copy)})
    assert len(dispatched) == 1 and asked == []
    image_tool._handle_image_generate({"prompt": "beach", "image_url": str(owned[named].path)})  # its own
    assert len(dispatched) == 2 and len(asked) == 1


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
    monkeypatch.setattr(gate, "_session_approved", {})  # the session grant below ends with this test
    monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    _route_to_example_provider(monkeypatch, image_tool, [])
    asked = []
    monkeypatch.setattr("tools.terminal_tool._get_approval_callback",
                        lambda: lambda command, description, **kw: asked.append(description) or "session")
    image_tool._handle_image_generate({"prompt": "beach", "image_url": str(first.path)})
    image_tool._handle_image_generate({"prompt": "beach", "image_url": str(first.path)})
    assert len(asked) == 1  # the session grant covers the same photo
    swapped = save_reference(_png(tmp_path / "s.png", (0, 0, 0)), "product", replace=True)
    image_tool._handle_image_generate({"prompt": "beach", "image_url": str(swapped.path)})
    assert len(asked) == 2  # different content under the same name is asked about again


def test_every_send_route_asks_for_the_destination_that_actually_receives_the_photo(tmp_path, monkeypatch):
    """The approval sees the same normalized sources the provider gets (a bare-string reference list,
    an upper-case ``FILE://`` URL) and names the route that sends them: a Krea model with no reachable
    Krea gateway is sent to FAL, so FAL is the destination asked about."""
    import tools.image_generation_tool as image_tool
    from approval import gate

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for name in ("HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK", "HERMES_YOLO_MODE", "KREA_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    saved = save_reference(_png(tmp_path / "p.png", (5, 5, 5)), "product")
    asked, sent = [], []
    monkeypatch.setattr("tools.terminal_tool._get_approval_callback",
                        lambda: lambda command, description, **kw: asked.append(description) or "deny")
    _route_to_example_provider(monkeypatch, image_tool, sent)
    for args in ({"reference_image_urls": str(saved.path)}, {"image_url": f"FILE://{saved.path}"}):
        image_tool._handle_image_generate({"prompt": "beach", **args})
    assert sent == [] and len(asked) == 2 and all("Example Images · m2" in a for a in asked)

    monkeypatch.undo()  # back to the real routing, with a Krea model and no Krea gateway
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    monkeypatch.delenv("KREA_API_KEY", raising=False)
    (tmp_path / "config.yaml").write_text("image_gen:\n  model: krea-2-medium\n", encoding="utf-8")
    monkeypatch.setattr("tools.terminal_tool._get_approval_callback",
                        lambda: lambda command, description, **kw: asked.append(description) or "deny")
    monkeypatch.setattr(image_tool, "_submit_fal_request", lambda *a, **k: sent.append(k) or object())
    image_tool._handle_image_generate({"prompt": "beach", "image_url": str(saved.path)})
    assert sent == [] and len(asked) == 3 and "FAL.ai" in asked[2] and "Krea" not in asked[2]


def test_saved_photo_read_through_a_sandbox_mount_is_asked_about_and_sent_as_the_approved_bytes(tmp_path, monkeypatch):
    """Under a non-local terminal backend the saved path is read inside the sandbox (a volume mounted at
    the same path) and becomes a ``data:`` URL before any route runs. It is still the saved photo: asked
    about at the route, refused with nobody to ask, and on approval the provider gets exactly the bytes
    the approval named (the sandbox's copy, flagged when it differs from the saved photo)."""
    import base64
    import hashlib

    import tools.image_generation_tool as image_tool
    from tools import image_source
    from approval import gate

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    for name in ("HERMES_INTERACTIVE", "HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(gate, "_session_approved", {})
    saved = save_reference(_png(tmp_path / "p.png", (5, 5, 5)), "product")
    in_sandbox = {str(saved.path): _png(tmp_path / "mounted.png", (6, 6, 6)).read_bytes()}

    async def sandbox_read(src, task_id, **kw):  # the mount serves its own copy of that path
        return "data:image/png;base64," + base64.b64encode(in_sandbox[src]).decode()
    monkeypatch.setattr(image_source, "resolve_local_source_to_data_url", sandbox_read)
    sent = []
    _route_to_example_provider(monkeypatch, image_tool, sent)

    monkeypatch.setattr("tools.terminal_tool._get_approval_callback", lambda: None)
    nobody = image_tool._handle_image_generate({"prompt": "beach", "image_url": str(saved.path)})
    assert "BLOCKED" in nobody and sent == []

    asked = []
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.setattr("tools.terminal_tool._get_approval_callback",
                        lambda: lambda command, description, **kw: asked.append(description) or "once")
    image_tool._handle_image_generate({"prompt": "beach", "reference_image_urls": [str(saved.path)]})
    digest = hashlib.sha256(in_sandbox[str(saved.path)]).hexdigest()
    assert len(asked) == 1 and "Example Images · m2" in asked[0] and digest[:12] in asked[0] and "differ" in asked[0]
    [ref] = sent[0]["reference_image_urls"]
    assert base64.b64decode(ref.partition(",")[2]) == in_sandbox[str(saved.path)]
