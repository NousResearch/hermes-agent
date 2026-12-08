"""Ctrl+C / Esc Esc peel off one attached image per press before they touch the typed draft."""
from types import SimpleNamespace
from unittest.mock import MagicMock

from cli import HermesCLI


def _cli(images):
    cli = HermesCLI.__new__(HermesCLI)
    cli._attached_images = list(images)
    cli._should_exit = False
    return cli


def _event(text=""):
    buf = SimpleNamespace(text=text, reset=MagicMock())
    return SimpleNamespace(app=SimpleNamespace(
        current_buffer=buf, exit=MagicMock(), invalidate=MagicMock()))


def test_ctrl_c_drops_one_image_and_keeps_the_typed_draft():
    cli = _cli(["/a.png", "/b.png"])
    event = _event("look at these")

    cli._tui_clear_or_exit(event)

    assert cli._attached_images == ["/a.png"]
    assert event.app.current_buffer.text == "look at these"
    event.app.current_buffer.reset.assert_not_called()
    event.app.exit.assert_not_called()


def test_ctrl_c_walks_the_images_down_before_it_clears_text():
    cli = _cli(["/a.png", "/b.png"])
    event = _event("look at these")

    cli._tui_clear_or_exit(event)
    cli._tui_clear_or_exit(event)

    assert cli._attached_images == []
    event.app.current_buffer.reset.assert_not_called()

    cli._tui_clear_or_exit(event)

    event.app.current_buffer.reset.assert_called_once()
    event.app.exit.assert_not_called()


def test_ctrl_c_exits_once_the_draft_is_empty():
    cli = _cli([])
    event = _event("")

    cli._tui_clear_or_exit(event)

    event.app.exit.assert_called_once()
    assert cli._should_exit is True


def test_esc_esc_peels_an_image_instead_of_discarding_the_draft():
    cli = _cli(["/a.png", "/b.png"])
    event = _event("captioned draft")

    cli._tui_handle_double_escape(event)

    assert cli._attached_images == ["/a.png"]
    event.app.current_buffer.reset.assert_not_called()

    cli._tui_handle_double_escape(event)
    cli._tui_handle_double_escape(event)

    event.app.current_buffer.reset.assert_called_once_with(append_to_history=True)
    assert cli._attached_images == []


def test_esc_esc_with_no_images_still_discards_the_draft():
    cli = _cli([])
    event = _event("captioned draft")

    cli._tui_handle_double_escape(event)

    event.app.current_buffer.reset.assert_called_once_with(append_to_history=True)
