"""One ``MEDIA:`` keyword listing several files sends every file, and text that is no list reads as before."""

import os

import pytest

from gateway.platforms.base import BasePlatformAdapter


@pytest.fixture
def files(tmp_path):
    for name in ("first image.png", "second, final.png", "it's.png", "a.png", "b.zzz", ".env"):
        (tmp_path / name).write_bytes(b"x")
    return lambda name: str(tmp_path / name)


def _extract(text):
    media, cleaned = BasePlatformAdapter.extract_media(text)
    assert BasePlatformAdapter.strip_media_directives_for_display(text).strip() == cleaned
    return [os.path.basename(path) for path, _voice in media], cleaned


def test_every_listed_file_is_sent_and_leaves_the_text(files):
    spaced, comma, quote, a, odd = map(files, ("first image.png", "second, final.png", "it's.png", "a.png", "b.zzz"))
    for text, names, rest in (
        (f'Done: MEDIA:"{spaced}" "{comma}"', ["first image.png", "second, final.png"], "Done:"),
        (f'MEDIA:"{spaced}", "{quote}", "{odd}" and that is all', ["first image.png", "it's.png", "b.zzz"], "and that is all"),
        (f"MEDIA:`{a}` `{spaced}`", ["a.png", "first image.png"], ""),
        (f"MEDIA:{spaced}, {comma} are the charts", ["first image.png", "second, final.png"], "are the charts"),
        (f"MEDIA:{a}, {odd}, {spaced}", ["a.png", "b.zzz", "first image.png"], ""),
        (f'MEDIA:"{a}" "{a}.gone" "{spaced}"', ["a.png", "first image.png"], f'"{a}.gone"'),
    ):
        got, cleaned = _extract(text)
        assert (sorted(got), cleaned) == (sorted(names), rest), text


def test_text_that_is_not_a_list_and_protected_files_read_as_before(files):
    comma, a, odd, env = map(files, ("second, final.png", "a.png", "b.zzz", ".env"))
    for text, name, rest in (
        (f"MEDIA:{comma}", "second, final.png", ""),
        (f"MEDIA:{a} /help shows more", "a.png", "/help shows more"),
        (f'MEDIA:"{a}" "the chart"', "a.png", '"the chart"'),
        (f"MEDIA:{a} `{odd}`", "a.png", f"`{odd}`"),
        (f"MEDIA:{a}, {odd} has the details", "a.png", f", {odd} has the details"),
        (f'MEDIA:"{a}" "{env}"', "a.png", f'"{env}"'),
        (f"MEDIA:{a}, {env}", "a.png", f", {env}"),
    ):
        assert _extract(text) == ([name], rest), text
