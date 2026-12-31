"""A silenced link keeps the brackets and full stop around it."""

from speech.synthesis.text_normalize import prepare_spoken_text


def test_prepare_spoken_text_keeps_brackets_and_full_stop_around_a_silenced_url():
    # "(https://x)" used to leave a lone "(", and "Visit https://x.com." lost its full stop.
    assert prepare_spoken_text("See the docs (https://example.com/docs) for details.") == "See the docs for details."
    assert prepare_spoken_text("Visit https://example.com. Then reply.") == "Visit. Then reply."
    assert prepare_spoken_text("Read https://en.wikipedia.org/wiki/Mercury_(planet) today.") == "Read today."
    assert prepare_spoken_text("Card (see https://trello.com/c/x, the board).") == "Card (see, the board)."
