"""The TUI's `/verbose details|density` forms complete the detail sections and modes."""

from tui_gateway import server


def _complete(text):
    return server.handle_request({"id": "1", "method": "complete.slash", "params": {"text": text}})["result"]


def test_verbose_offers_the_tui_only_modes():
    texts = {item["text"] for item in _complete("/verbose d")["items"]}
    assert {"details", "density"} <= texts


def test_verbose_details_completes_its_sections_and_modes():
    for suffix, want in (("", " thinking"), (" t", "thinking"), (" thinking e", "expanded")):
        merged = _complete("/verbose details" + suffix)
        assert want in [i["text"] for i in merged["items"]]
        assert merged["replace_from"] == (len("/verbose details") if not suffix else len("/verbose details" + suffix) - len(suffix.split()[-1]))


def test_verbose_details_offers_the_diffs_section_and_its_modes():
    roots = [i["text"] for i in _complete("/verbose details")["items"]]
    assert " diffs" in roots
    assert [i["text"] for i in _complete("/verbose details d")["items"]] == ["diffs"]

    modes = [i["text"] for i in _complete("/verbose details diffs ")["items"]]
    assert {"hidden", "collapsed", "expanded", "reset"} <= set(modes)
    assert [i["text"] for i in _complete("/verbose details diffs c")["items"]] == ["collapsed"]


def test_bare_details_is_no_longer_a_completion_root():
    """`/details` folded into `/verbose details`: its section words complete only there."""
    for suffix in ("", " t", " thinking e"):
        texts = [i["text"] for i in _complete("/details" + suffix)["items"]]
        assert not {" thinking", "thinking", "expanded"} & set(texts)
