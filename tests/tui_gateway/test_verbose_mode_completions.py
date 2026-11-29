"""The TUI's `/verbose details|density` forms complete like `/details` and `/density` do."""

from tui_gateway import server


def _complete(text):
    return server.handle_request({"id": "1", "method": "complete.slash", "params": {"text": text}})["result"]


def test_verbose_offers_the_tui_only_modes():
    texts = {item["text"] for item in _complete("/verbose d")["items"]}
    assert {"details", "density"} <= texts


def test_verbose_details_reuses_the_details_argument_completion():
    for suffix in ("", " t", " thinking e"):
        legacy, merged = _complete("/details" + suffix), _complete("/verbose details" + suffix)
        assert [i["text"] for i in merged["items"]] == [i["text"] for i in legacy["items"]]
        assert merged["items"]
        assert merged["replace_from"] - len("/verbose details") == legacy["replace_from"] - len("/details")
