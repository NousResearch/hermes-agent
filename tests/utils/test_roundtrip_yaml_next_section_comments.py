"""`hermes config set <key> []` / `{}` must not delete the comment block that introduces the *next* key.

ruamel stores the comment lines that follow a collection's last entry (blank line, a section banner,
the next key's own description) on that last entry. Emptying or truncating the collection drops the
entry and the next section's comments with it, while the file still loads, so nothing reports it.
"""

import difflib
from pathlib import Path

import pytest

import hermes_yaml as yaml

from utils import atomic_roundtrip_yaml_save, atomic_roundtrip_yaml_update
from utils.files import atomic_roundtrip_yaml_patch

EXAMPLE = Path(__file__).resolve().parents[2] / "cli-config.yaml.example"


@pytest.mark.parametrize(
    "removed, doc",
    [
        ("emptied list", "sec:\n  - a\n  # NOTE below\nb: 2\n"),
        ("emptied map", "a: 1\nsec:\n  x: 1\n# NOTE below\nb: 2\n"),
        ("list tail", "sec:\n  - a\n  - b\n\n# NOTE below\nb: 2\n"),
        ("whole section", "a: 1\nsec:\n  x: 1\n  w: 2\n\n# NOTE below\nb: 2\n"),
    ],
)
def test_save_keeps_the_next_keys_comment(tmp_path, removed, doc):
    path = tmp_path / "config.yaml"
    path.write_text(doc, encoding="utf-8")
    state = yaml.safe_load(doc)
    if removed == "whole section":
        state.pop("sec")
    elif removed == "list tail":
        state["sec"].pop()
    else:
        state["sec"].clear()

    atomic_roundtrip_yaml_save(path, state)

    text = path.read_text(encoding="utf-8")
    assert "# NOTE below" in text, text
    assert yaml.safe_load(text) == state


def test_save_splits_only_divergent_aliases(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("first: &items [a, b]\nsecond: *items\nthird: *items\n", encoding="utf-8")
    desired = {"first": ["a", "c"], "second": ["a", "b"], "third": ["a", "c"]}
    atomic_roundtrip_yaml_save(path, desired)
    saved = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert saved == desired
    assert saved["first"] is saved["third"]


def _last_line(node) -> int:
    """0-based line of the last data entry inside a non-empty round-trip collection."""
    if isinstance(node, dict):
        key = next(reversed(node))
        child, line = node[key], node.lc.data[key][2]
    else:
        child, line = node[-1], node.lc.data[len(node) - 1][0]
    return _last_line(child) if isinstance(child, (dict, list)) and child else line


def _shipped_cases():
    data = yaml.roundtrip_yaml().load(EXAMPLE.read_text(encoding="utf-8"))
    cases = []
    for key, value in data.items():
        if isinstance(value, (dict, list)) and value:
            cases.append(pytest.param(key, _last_line(value), id=key))
            if isinstance(value, dict):
                cases += [
                    pytest.param(f"{key}.{k}", _last_line(v), id=f"{key}.{k}")
                    for k, v in value.items()
                    if isinstance(v, (dict, list)) and v
                ]
    return cases


@pytest.mark.parametrize("key_path, last", _shipped_cases())
def test_config_set_empty_keeps_every_comment_after_the_block(tmp_path, key_path, last):
    """Every collection in the shipped example config: emptying it may drop the block's own
    commented options, never a comment line that comes after the block's last data line."""
    src = EXAMPLE.read_text(encoding="utf-8")
    lines = src.splitlines()
    current = yaml.safe_load(src)
    for part in key_path.split("."):
        current = current[part]
    path = tmp_path / "config.yaml"
    path.write_text(src, encoding="utf-8")

    atomic_roundtrip_yaml_update(
        path, key_path, [] if isinstance(current, list) else {}
    )

    after = path.read_text(encoding="utf-8").splitlines()
    ops = difflib.SequenceMatcher(None, lines, after, autojunk=False).get_opcodes()
    lost = [
        lines[i]
        for tag, i1, i2, _, _ in ops
        if tag in ("delete", "replace")
        for i in range(i1, i2)
        if i > last and lines[i].lstrip().startswith("#")
    ]
    assert not lost, (
        f"config set {key_path} deleted the next section's comments:\n"
        + "\n".join(lost)
    )


@pytest.mark.parametrize(
    ("doc", "key_path"),
    [
        pytest.param("a: 1\n\n# NOTE below\nb: 2\n", "a", id="top-level-first-key"),
        pytest.param("sec:\n  a: 1\n  # NOTE below\n  b: 2\n", "sec.a", id="nested-first-key"),
        pytest.param("sec:  # sec note\n  a:\n    x: 1\n\n  # NOTE below\n  b: 2\n", "sec.a", id="commented-parent-first-submap"),
    ],
)
def test_removing_first_key_of_non_empty_mapping_keeps_second_keys_comment(tmp_path, doc, key_path):
    """Removing the first key of a mapping (where ``prev`` is None) must move the lines that
    introduce the second key onto that second key instead of dropping them."""
    for writer in ("update", "save"):
        path = tmp_path / f"{writer}.yaml"
        path.write_text(doc, encoding="utf-8")
        if writer == "update":
            atomic_roundtrip_yaml_update(path, key_path, None)
        else:
            state = yaml.safe_load(doc)
            if "." in key_path:
                parent, child = key_path.split(".")
                state[parent].pop(child)
            else:
                state.pop(key_path)
            atomic_roundtrip_yaml_save(path, state)

        text = path.read_text(encoding="utf-8")
        assert "# NOTE below" in text, f"{writer} dropped second key's comment:\n{text}"
        assert text.index("# NOTE below") < text.index("b: 2"), text


@pytest.mark.parametrize(
    ("doc", "empty_write", "refill_write", "last_entry"),
    [
        pytest.param(
            "display:  # display note\n  skin: default\n\n# === Next Section ===\nagent:\n  max_turns: 60\n",
            lambda p: atomic_roundtrip_yaml_update(p, "display", {}),
            lambda p: atomic_roundtrip_yaml_update(p, "display.skin", "dark"),
            "skin: dark",
            id="update-empty-map-then-set-child",
        ),
        pytest.param(
            "display:  # display note\n  skin: default\n\n# === Next Section ===\nagent:\n  max_turns: 60\n",
            lambda p: atomic_roundtrip_yaml_save(p, {"display": {}, "agent": {"max_turns": 60}}),
            lambda p: atomic_roundtrip_yaml_save(p, {"display": {"skin": "dark"}, "agent": {"max_turns": 60}}),
            "skin: dark",
            id="save-empty-map-then-refill",
        ),
        pytest.param(
            "kanban:\n  dispatch_profiles:  # note\n    - mordecai\n\n  # interval note\n  dispatch_interval_seconds: 60\n",
            lambda p: atomic_roundtrip_yaml_update(p, "kanban.dispatch_profiles", []),
            lambda p: atomic_roundtrip_yaml_update(p, "kanban.dispatch_profiles", ["mordecai"]),
            "- mordecai",
            id="update-empty-list-then-refill",
        ),
        pytest.param(
            "sec:\n  x: 1\n\n# === Next Section ===\nb: 2\n",
            lambda p: None,
            lambda p: atomic_roundtrip_yaml_update(p, "sec", {"z": 2}),
            "z: 2",
            id="update-replace-map-with-plain-dict",
        ),
        pytest.param(
            "sec: null  # inline\n\n# === Next Section ===\nb: 2\n",
            lambda p: None,
            lambda p: atomic_roundtrip_yaml_update(p, "sec.sub.z", 2),
            "z: 2",
            id="update-scalar-to-nested-map",
        ),
    ],
)
def test_filling_or_replacing_collection_keeps_next_section_comment_after_it(
    tmp_path, doc, empty_write, refill_write, last_entry
):
    """When an empty/scalar key is filled or a collection is replaced, the next section's banner
    must follow the new collection's last entry rather than moving inside the collection above it."""
    path = tmp_path / "config.yaml"
    path.write_text(doc, encoding="utf-8")
    empty_write(path)
    refill_write(path)

    text = path.read_text(encoding="utf-8")
    banner = "# === Next Section ===" if "# === Next Section ===" in doc else "# interval note"
    assert banner in text, text
    assert text.index(last_entry) < text.index(banner), (
        f"next section comment moved inside collection above {last_entry!r}:\n{text}"
    )


@pytest.mark.parametrize(
    ("doc", "grow_write", "new_tail"),
    [
        pytest.param(
            "sec:\n  - a\n\n# === Next Section ===\nb: 2\n",
            lambda p: atomic_roundtrip_yaml_save(p, {"sec": ["a", "new_item"], "b": 2}),
            "- new_item",
            id="save-grow-list",
        ),
        pytest.param(
            "sec:\n  x: 1\n\n# === Next Section ===\nb: 2\n",
            lambda p: atomic_roundtrip_yaml_save(p, {"sec": {"x": 1, "z": 2}, "b": 2}),
            "z: 2",
            id="save-grow-map",
        ),
        pytest.param(
            "sec:\n  x: 1\n\n# === Next Section ===\nb: 2\n",
            lambda p: atomic_roundtrip_yaml_update(p, "sec.z", 2),
            "z: 2",
            id="update-grow-map",
        ),
        pytest.param(
            "sec:\n  x: 1\n\n# === Next Section ===\nb: 2\n",
            lambda p: atomic_roundtrip_yaml_update(p, "sec.sub.z", 2),
            "z: 2",
            id="update-grow-map-nested",
        ),
    ],
)
def test_growing_collection_moves_next_section_comment_to_new_tail(tmp_path, doc, grow_write, new_tail):
    """Appending to a list or adding a new key to a mapping must move the following section's
    banner to the new tail entry instead of leaving it between the old tail and the new entry."""
    path = tmp_path / "config.yaml"
    path.write_text(doc, encoding="utf-8")
    grow_write(path)

    text = path.read_text(encoding="utf-8")
    assert text.index(new_tail) < text.index("# === Next Section ==="), (
        f"next section comment was stranded before {new_tail!r}:\n{text}"
    )


# Values that end at a bracket, or have no entries. ruamel files the lines around them in places of
# their own: on the next key, on the value, or on the block list that ends in one.
INLINE = {
    "list": "v: [a, b]\n",
    "map": "v: {a: 1}\n",
    "list with a note": "v: [a, b]  # own note\n",
    "map ending in a list": "v:\n  w: 1\n  x: [a]\n",
    "list of maps": "v:\n  - {a: 1}\n  - {b: 2}\n",
    "list of maps with a note": "v:\n  - {a: 1}  # own note\n",
    "empty": "v: []\n",
    "null": "v:\n",
}
ABOVE = "\n# ==== Old ====\n# option: 1\n#   sub: 2\n"
BELOW = "\n# NOTE below\nb: 2\n"


def _delete(path: Path, key: str, writer: str) -> str:
    if writer == "update":
        atomic_roundtrip_yaml_update(path, key, None)
    else:
        state = yaml.safe_load(path.read_text(encoding="utf-8"))
        del state[key]
        atomic_roundtrip_yaml_save(path, state)
    return path.read_text(encoding="utf-8")


@pytest.mark.parametrize("writer", ["update", "save"])
@pytest.mark.parametrize("text", ["p: |\n  hi\n", "p: >-\n  hi\n  you\n", "t:\n  p: |\n    hi\n", "t:\n  - |\n    hi\n"])
@pytest.mark.parametrize("inline", ["v: [a]  # own note\n", "v:\n  - {a: 1}\n", "v:\n  - a\n"])
def test_an_indented_comment_moved_below_block_text_stays_a_comment(tmp_path, text, inline, writer):
    """Block text takes in every line indented like it, so the save guard used to refuse the delete."""
    path = tmp_path / "config.yaml"
    path.write_text(f"{text}{inline}    # - option\nb: 2\n", encoding="utf-8")
    want = yaml.safe_load(f"{text}b: 2\n")
    after = _delete(path, "v", writer)
    assert yaml.safe_load(after) == want
    assert after.count("# - option") == 1, after
    assert after.index("hi") < after.index("# - option") < after.index("b: 2"), after


@pytest.mark.parametrize("anchor", ["a: &x\n  - 1\n", "a: &x\n  - [1]\n", "a: &x\n  w: 1\n"])
def test_editing_an_alias_leaves_the_anchors_comment_in_place(tmp_path, anchor):
    path = tmp_path / "config.yaml"
    path.write_text(f"{anchor}# after a\nm: 1\nb: *x\nc: *x\n", encoding="utf-8")
    atomic_roundtrip_yaml_update(path, "b", None)
    assert path.read_text(encoding="utf-8") == f"{anchor}# after a\nm: 1\nc: *x\n"
    atomic_roundtrip_yaml_update(path, "d", 1)
    assert path.read_text(encoding="utf-8") == f"{anchor}# after a\nm: 1\nc: *x\nd: 1\n"


@pytest.mark.parametrize("writer", ["update", "save"])
def test_indented_comment_on_next_key_below_block_text_stays_a_comment(tmp_path, writer):
    path = tmp_path / "config.yaml"
    doc_two = "p: |\n  hi\nq: []\n  # c1\nr: 1\nz: 2\n"
    path.write_text(doc_two, encoding="utf-8")
    _delete(path, "r", writer)
    after = _delete(path, "q", writer)
    assert yaml.safe_load(after) == {"p": "hi\n", "z": 2}
    assert after.count("# c1") == 1, after
    assert after.index("hi") < after.index("# c1") < after.index("z: 2"), after

    doc_blank = "p: |\n  hi\nq: []\n\n  # c1\nr: 1\nz: 2\n"
    path.write_text(doc_blank, encoding="utf-8")
    _delete(path, "r", writer)
    after = _delete(path, "q", writer)
    assert yaml.safe_load(after) == {"p": "hi\n", "z": 2}
    assert after.count("# c1") == 1, after


def test_indented_comment_after_non_adjacent_key_keeps_indentation(tmp_path):
    path = tmp_path / "config.yaml"
    doc = "p: |\n  hi\nb: 2\n  # indented under b\nc: 3\n"
    path.write_text(doc, encoding="utf-8")
    atomic_roundtrip_yaml_update(path, "d", 4)
    assert path.read_text(encoding="utf-8") == f"{doc}d: 4\n"


@pytest.mark.parametrize("writer", ["update", "patch", "save"])
def test_deleting_key_after_list_item_anchor_alias_keeps_anchor_eol(tmp_path, writer):
    path = tmp_path / "config.yaml"
    doc = "k0:\n  - &A hello  # anchor_eol\nk1: *A\n\nk2: 2\n"
    path.write_text(doc, encoding="utf-8")
    if writer == "update":
        atomic_roundtrip_yaml_update(path, "k2", None)
    elif writer == "patch":
        atomic_roundtrip_yaml_patch(path, unset_keys=["k2"])
    else:
        atomic_roundtrip_yaml_save(path, {"k0": ["hello"], "k1": "hello"})
    after = path.read_text(encoding="utf-8")
    assert "# anchor_eol" in after, after
    assert after.index("&A hello  # anchor_eol") < after.index("k1: *A"), after


@pytest.mark.parametrize(
    ("doc", "new_k1", "new_k0"),
    [
        pytest.param(
            "k0: &A [a, b]  # anchor_eol\n# after_anchor\nm: 1\nk1: *A\n# after_alias\nk2: 2\n",
            ["z"],
            ["z"],
            id="flow-list",
        ),
        pytest.param(
            "k0: &A {x: 1}  # anchor_eol\n# after_anchor\nm: 1\nk1: *A\n# after_alias\nk2: 2\n",
            {"y": 2},
            {"y": 2},
            id="flow-map",
        ),
    ],
)
def test_deleting_or_setting_flow_alias_keeps_anchor_comments_unshared(tmp_path, doc, new_k1, new_k0):
    path = tmp_path / "config.yaml"
    state = yaml.safe_load(doc)

    for writer in ("update", "patch", "save"):
        path.write_text(doc, encoding="utf-8")
        if writer == "update":
            atomic_roundtrip_yaml_update(path, "k1", None)
        elif writer == "patch":
            atomic_roundtrip_yaml_patch(path, unset_keys=["k1"])
        else:
            atomic_roundtrip_yaml_save(path, {k: v for k, v in state.items() if k != "k1"})
        after = path.read_text(encoding="utf-8")
        assert after.count("# anchor_eol") == 1, after
        assert after.count("# after_anchor") == 1, after
        assert after.index("# after_anchor") < after.index("m: 1") < after.index("# after_alias"), after

    path.write_text(doc, encoding="utf-8")
    atomic_roundtrip_yaml_update(path, "k1", new_k1)
    after = path.read_text(encoding="utf-8")
    assert after.count("# anchor_eol") == 1, after
    assert after.count("# after_anchor") == 1, after
    assert after.index("# after_anchor") < after.index("m: 1") < after.index("k1:") < after.index("# after_alias"), after

    path.write_text(doc, encoding="utf-8")
    atomic_roundtrip_yaml_save(path, {**state, "k1": new_k1})
    after = path.read_text(encoding="utf-8")
    assert after.count("# anchor_eol") == 1, after
    assert after.count("# after_anchor") == 1, after
    assert after.index("# after_anchor") < after.index("m: 1") < after.index("k1:") < after.index("# after_alias"), after

    path.write_text(doc, encoding="utf-8")
    atomic_roundtrip_yaml_save(path, {**state, "k0": new_k0})
    after = path.read_text(encoding="utf-8")
    assert after.count("# anchor_eol") == 1, after
    assert after.count("# after_anchor") == 1, after
    assert after.index("# after_anchor") < after.index("m: 1") < after.index("k1:") < after.index("# after_alias"), after


def test_comment_between_anchor_key_and_first_item_and_after_alias(tmp_path):
    path = tmp_path / "config.yaml"
    doc = "k0: &A\n# c2\n  - 1\nk1: *A\n# between\nm: 1\nz: 2\n"

    path.write_text(doc, encoding="utf-8")
    atomic_roundtrip_yaml_update(path, "k1", None)
    assert path.read_text(encoding="utf-8") == "k0:\n# c2\n  - 1\n# between\nm: 1\nz: 2\n"

    path.write_text(doc, encoding="utf-8")
    atomic_roundtrip_yaml_update(path, "k1", [9])
    assert path.read_text(encoding="utf-8") == "k0:\n# c2\n  - 1\nk1:\n  - 9\n# between\nm: 1\nz: 2\n"

    path.write_text(doc, encoding="utf-8")
    atomic_roundtrip_yaml_save(path, {"k0": [1], "k1": [9], "m": 1, "z": 2})
    assert path.read_text(encoding="utf-8") == "k0:\n# c2\n  - 1\nk1:\n  - 9\n# between\nm: 1\nz: 2\n"

    path.write_text(doc, encoding="utf-8")
    atomic_roundtrip_yaml_save(path, {"k0": [9], "k1": [1], "m": 1, "z": 2})
    assert path.read_text(encoding="utf-8") == "k0:\n# c2\n  - 9\nk1:\n  - 1\n# between\nm: 1\nz: 2\n"

    path.write_text(doc, encoding="utf-8")
    atomic_roundtrip_yaml_update(path, "m", None)
    assert path.read_text(encoding="utf-8") == "k0: &A\n# c2\n  - 1\nk1: *A\n# between\nz: 2\n"

    path.write_text("a: &x\n  - 1\nb: *x\n# between\nm: 1\nz: 2\n", encoding="utf-8")
    atomic_roundtrip_yaml_update(path, "m", None)
    assert path.read_text(encoding="utf-8") == "a: &x\n  - 1\nb: *x\n# between\nz: 2\n"


def test_setting_scalar_alias_does_not_duplicate_anchor_comments(tmp_path):
    path = tmp_path / "config.yaml"
    doc = "k0: &A hello  # anchor_eol\n# after_anchor\nm: 1\nk1: *A\n# after_alias\nk2: 2\n"
    path.write_text(doc, encoding="utf-8")
    atomic_roundtrip_yaml_save(path, {"k0": "hello", "m": 1, "k1": "bye", "k2": 2})
    after = path.read_text(encoding="utf-8")
    assert after.count("# anchor_eol") == 1, after
    assert after.count("# after_anchor") == 1, after
    assert after.index("# after_anchor") < after.index("m: 1") < after.index("k1: bye") < after.index("# after_alias"), after


@pytest.mark.parametrize("writer", ["update", "save"])
def test_empty_last_list_item_eol_comment_stays_with_list_on_append(tmp_path, writer):
    path = tmp_path / "config.yaml"
    path.write_text("k1:\n  - v1\n  -  # item_eol\n", encoding="utf-8")
    if writer == "update":
        atomic_roundtrip_yaml_update(path, "k2", 2)
    else:
        atomic_roundtrip_yaml_save(path, {"k1": ["v1", None], "k2": 2})
    after = path.read_text(encoding="utf-8")
    assert "# item_eol" in after, after
    assert after.index("# item_eol") < after.index("k2: 2"), after


def test_deleting_anchor_ending_in_empty_block_scalar_keeps_alias_eol_comment(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("k3: &A1\n  k4: |\n# c6\nk6: *A1  # c7\n", encoding="utf-8")
    atomic_roundtrip_yaml_patch(path, unset_keys=["k3"])
    after = path.read_text(encoding="utf-8")
    assert yaml.safe_load(after) == {"k6": {"k4": ""}}
    assert "# c6" in after and "# c7" in after, after


def test_replacing_all_keys_in_list_item_map_after_empty_block_scalar_parses(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text('k6: \n\n-\n  k7: "v8"\n\n  k9: >\n', encoding="utf-8")
    want = {"k6": [{"n13": "n14", "n15": ["n13"]}]}
    atomic_roundtrip_yaml_save(path, want)
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == want


def test_diverging_block_map_alias_does_not_duplicate_anchor_comments(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("k0: &A\n  k4: |\n# after_anchor\nm: 1\nk1: *A\nk2: 2\n", encoding="utf-8")
    want = {"k0": {"k4": ""}, "m": 1, "k1": {"z": 9}, "k2": 2}
    atomic_roundtrip_yaml_save(path, want)
    after = path.read_text(encoding="utf-8")
    assert yaml.safe_load(after) == want
    assert after.count("# after_anchor") == 1, after


def test_deleting_block_scalar_anchor_with_surviving_alias_does_not_duplicate_comment(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("k1: |\n  t2\nk3: &A1 |\n  t4\n# c3\nk5: *A1\n", encoding="utf-8")
    atomic_roundtrip_yaml_patch(path, unset_keys=["k3"])
    after = path.read_text(encoding="utf-8")
    assert yaml.safe_load(after) == {"k1": "t2\n", "k5": "t4\n"}
    assert after.count("# c3") == 1, after


def test_synthetic_comment_token_does_not_crash_alias_merge_comments(tmp_path):
    path = tmp_path / "config.yaml"
    doc = "k1: &A1 v2  # c1\nk3:  # c3\n  - []\n  -\n    # c5: 1\n    - *A1\n    - *A1\nk4: >-\n  t5\n# c6: 1\nk6: *A1\n"
    path.write_text(doc, encoding="utf-8")
    atomic_roundtrip_yaml_update(path, "k4", None)
    after = path.read_text(encoding="utf-8")
    assert yaml.safe_load(after) == {"k1": "v2", "k3": [[], ["v2", "v2"]], "k6": "v2"}
    assert "# c6: 1" in after, after


@pytest.mark.parametrize(
    ("doc", "state"),
    [
        pytest.param(
            "k0_0: &A1 {x: 1}  # eol2\nk0_2:  # eol4\n  - *A1\n  - \n",
            {"k0_0": "new", "k0_2": [{"x": 1}, None]},
            id="diverged-flow-map-alias-with-null-sibling",
        ),
        pytest.param(
            "k0_0: &A1 {x: 1}  # eol1\nk0_1: *A1\nk0_2:  # eol3\n  - *A1\n  - {z: 1}\n",
            {"k0_0": [], "k0_1": {"x": ["z"]}, "k0_2": [{"x": ["z"]}, {"z": 1}]},
            id="diverged-flow-map-alias-with-flow-sibling",
        ),
    ],
)
def test_diverging_flow_map_alias_inside_block_list_saves_cleanly(tmp_path, doc, state):
    path = tmp_path / "config.yaml"
    path.write_text(doc, encoding="utf-8")
    atomic_roundtrip_yaml_save(path, state)
    after = path.read_text(encoding="utf-8")
    assert yaml.safe_load(after) == state
    eol = "# eol2" if "# eol2" in doc else "# eol1"
    assert after.count(eol) == 1, after


def test_deleting_anchor_shared_across_containers_or_lists_does_not_duplicate_comment(tmp_path):
    path = tmp_path / "config.yaml"

    path.write_text("outer:\n  k1: &A1 |\n    t4\n  # after_k1\n  m: 1\nother:\n  k2: *A1\n", encoding="utf-8")
    atomic_roundtrip_yaml_update(path, "outer.k1", None)
    after = path.read_text(encoding="utf-8")
    assert yaml.safe_load(after) == {"outer": {"m": 1}, "other": {"k2": "t4\n"}}
    assert after.count("# after_k1") == 1, after

    path.write_text("k0: &A |-\n  txt\n# after_A\nouter:\n  k1: v1\n  k2:\n    - *A\n  k3: 1\n", encoding="utf-8")
    atomic_roundtrip_yaml_save(path, {"outer": {"k1": "v1", "k3": 1}})
    after = path.read_text(encoding="utf-8")
    assert yaml.safe_load(after) == {"outer": {"k1": "v1", "k3": 1}}
    assert after.count("# after_A") == 1, after


@pytest.mark.parametrize("new_value", [["z"], "new"])
def test_replacing_anchor_does_not_duplicate_comments_onto_alias(tmp_path, new_value):
    path = tmp_path / "config.yaml"
    path.write_text("k0: &A [1, 2]  # anchor_eol\n# after_anchor\nm: 1\nk1: *A\n", encoding="utf-8")
    atomic_roundtrip_yaml_update(path, "k0", new_value)
    after = path.read_text(encoding="utf-8")
    assert yaml.safe_load(after) == {"k0": new_value, "m": 1, "k1": [1, 2]}
    assert after.count("# anchor_eol") == 1, after
    assert after.count("# after_anchor") == 1, after


def test_comments_of_two_edits_in_one_save_keep_their_order(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("k:\n  - a\n  - [b]\n# two\nold:\n  - [c]\n# three\nz: 1\n", encoding="utf-8")
    atomic_roundtrip_yaml_save(path, {"k": ["a", {"m": 9}], "z": 1})
    text = path.read_text(encoding="utf-8")
    assert text.index("m: 9") < text.index("# two") < text.index("# three") < text.index("z: 1"), text


@pytest.mark.parametrize("writer", ["update", "save"])
@pytest.mark.parametrize("inline", INLINE.values(), ids=INLINE)
def test_deleting_a_key_around_an_inline_value_changes_no_other_line(tmp_path, inline, writer):
    path = tmp_path / "config.yaml"

    path.write_text(f"{inline}{ABOVE}old: 1\n{BELOW}", encoding="utf-8")
    assert _delete(path, "old", writer) == f"{inline}{ABOVE}{BELOW}"

    path.write_text(f"a: 1\n{ABOVE}{inline}{BELOW}", encoding="utf-8")
    assert _delete(path, "v", writer) == f"a: 1\n{ABOVE}{BELOW}"


@pytest.mark.parametrize("inline", INLINE.values(), ids=INLINE)
def test_deleting_neighbouring_keys_in_one_save_keeps_the_lines_between_them(tmp_path, inline):
    path = tmp_path / "config.yaml"
    path.write_text(f"{inline}# one\nold: 1\n# two\nolder: 2\n{BELOW}", encoding="utf-8")
    state = yaml.safe_load(path.read_text(encoding="utf-8"))
    del state["old"], state["older"]
    atomic_roundtrip_yaml_save(path, state)
    assert path.read_text(encoding="utf-8") == f"{inline}# one\n# two\n{BELOW}"


@pytest.mark.parametrize("inline", INLINE.values(), ids=INLINE)
def test_setting_a_key_around_an_inline_value_keeps_the_next_banner_below_it(tmp_path, inline):
    path = tmp_path / "config.yaml"
    section = "top:\n" + "".join(f"  {line}\n" for line in inline.splitlines())

    path.write_text(section + BELOW, encoding="utf-8")
    atomic_roundtrip_yaml_update(path, "top.new", 1)
    assert path.read_text(encoding="utf-8") == f"{section}  new: 1\n{BELOW}"

    atomic_roundtrip_yaml_update(path, "top.new", None)
    assert path.read_text(encoding="utf-8") == section + BELOW

    atomic_roundtrip_yaml_update(path, "top.v", ["c"])
    text = path.read_text(encoding="utf-8")
    assert text.endswith(f"- c\n{BELOW}"), text


def test_a_marker_after_a_final_inline_list_survives_a_set_and_unset(tmp_path):
    """#175541: the closing marker moved inside ``args``, so the tool that owns the markers later
    cut the list's opening line and left a lone ``]`` that no YAML parser accepts."""
    path = tmp_path / "config.yaml"
    doc = 'mcp_servers:\n  # tool:start\n  tool:\n    args: ["mcp", "serve"]\n  # tool:end\n'
    path.write_text(doc, encoding="utf-8")
    atomic_roundtrip_yaml_update(path, "foo", "bar")
    atomic_roundtrip_yaml_update(path, "foo", None)
    assert path.read_text(encoding="utf-8") == doc


@pytest.mark.parametrize("key", yaml.safe_load(EXAMPLE.read_text(encoding="utf-8")))
def test_unsetting_a_shipped_section_keeps_every_comment_outside_it(tmp_path, key):
    src = EXAMPLE.read_text(encoding="utf-8")
    lines, data = src.splitlines(), yaml.roundtrip_yaml().load(src)
    first, value = data.lc.key(key)[0], data[key]
    last = _last_line(value) if isinstance(value, (dict, list)) and value else first
    path = tmp_path / "config.yaml"
    path.write_text(src, encoding="utf-8")

    atomic_roundtrip_yaml_update(path, key, None)

    def comments(rows):
        return [row for row in rows if row.startswith("#")]

    after = path.read_text(encoding="utf-8").splitlines()
    assert comments(after) == comments(lines[:first] + lines[last + 1 :])
