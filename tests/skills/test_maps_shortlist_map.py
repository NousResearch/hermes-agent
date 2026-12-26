"""The maps shortlist page keeps its pins and its list in step across revisions."""
import copy
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAPS = ROOT / "skills" / "productivity" / "maps"


def _load():
    spec = importlib.util.spec_from_file_location("shortlist_map", MAPS / "scripts" / "shortlist_map.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _example():
    return json.loads((MAPS / "templates" / "shortlist-example.json").read_text(encoding="utf-8-sig"))


def _pins(page):
    return re.findall(r'<a class="pin" id="pin-([\w-]+)" href="#row-([\w-]+)"', page)


def _list_rows(page):
    places = page.split('<ol id="places">', 1)[1].split("</ol>", 1)[0]
    return re.findall(r'<li id="row-([\w-]+)"', places)


def test_closing_a_venue_drops_its_pin_and_row_and_ambiguous_places_stay_unpinned(tmp_path):
    shortlist_map = _load()
    first = _example()
    page, _ = shortlist_map.render(first)
    assert [p for p, _ in _pins(page)] == _list_rows(page) == ["lantern-noodle", "quay-grill", "olive-court"]

    revised = copy.deepcopy(first)
    revised["venues"][1]["status"] = "closed"
    source = tmp_path / "shortlist.json"
    source.write_text(json.dumps(revised), encoding="utf-8")
    out = tmp_path / "shortlist.html"
    assert shortlist_map.main([str(source), "--out", str(out)]) == 0
    page = out.read_text(encoding="utf-8-sig")

    assert [p for p, _ in _pins(page)] == _list_rows(page) == ["lantern-noodle", "olive-court"]
    assert "Left off because closed: Quay Grill" in page
    # Two Market Street matches: listed for confirmation, never guessed onto the map.
    assert "pin-corner-bistro" not in page
    unplaced = page.split('<ul id="unplaced">', 1)[1]
    assert 'id="row-corner-bistro"' in unplaced and "Ambiguous: 2 matches" in unplaced

    revised["venues"][3]["location"] = {"lat": 10.0070, "lon": 20.0010, "confirmed": True}
    page, summary = shortlist_map.render(revised)
    assert summary["placed"] == ["lantern-noodle", "olive-court", "corner-bistro"]
    assert '<ul id="unplaced">' not in page


def test_every_pin_is_a_keyboard_link_to_its_own_list_row():
    page, _ = _load().render(_example())
    pins = _pins(page)
    assert pins and all(pin == row for pin, row in pins)
    for pin, _ in pins:
        # A focusable link (Tab reaches it; Enter follows it) whose target row exists
        # and can take focus, plus a row link back to the pin.
        assert f'<li id="row-{pin}" tabindex="-1">' in page
        assert f'href="#pin-{pin}"' in page
    assert "row.focus()" in page and "aria-current" in page
    assert "<image" not in page, "tiles must stay off unless --tiles is passed"
