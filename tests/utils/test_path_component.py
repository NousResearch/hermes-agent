"""One value turned into one file or directory name."""

import pytest

from utils.path_component import path_component


@pytest.mark.parametrize("value", ["a1b2c3d4e5f6", "daily report", ".hidden", "a..b", "\u65e5\u6b21"])
def test_a_usable_value_is_its_own_name(value):
    assert path_component(f" {value} ") == value


@pytest.mark.parametrize("value", [
    "", None, " ", ".", "..", "../a", "/a", "a/b", "a\\b", "a\0b", "a" * 256,
    pytest.param("\u4e8b" * 100, marks=pytest.mark.platforms("linux")),
    pytest.param("\ud800", marks=pytest.mark.platforms("posix"))])
def test_an_unusable_value_gets_a_stable_name_of_its_own(value, tmp_path):
    name = path_component(value)
    assert name.startswith("unknown-") and name == path_component(f" {value or ''} ") != path_component(f"{value}x/")
    (tmp_path / "names" / name).mkdir(parents=True)
    assert [p.name for p in (tmp_path / "names").iterdir()] == [name]


def test_the_suffix_counts_towards_the_length_limit():
    assert path_component("a" * 251, suffix=".txt") == "a" * 251
    assert path_component("a" * 252, suffix=".txt").startswith("unknown-")


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("value", ["...", "a\tb"])
def test_posix_keeps_names_it_can_store(value):
    assert path_component(value) == value


@pytest.mark.platforms("macos", "windows")
def test_a_multibyte_name_within_the_hosts_own_limit_is_kept():
    assert path_component("\u4e8b" * 100) == "\u4e8b" * 100


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("value", ["...", ".. .", "a\tb", "C:", "report?", "a:b"])
def test_windows_renames_what_it_would_shorten_or_refuse(value):
    assert path_component(value).startswith("unknown-")
