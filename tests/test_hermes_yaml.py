"""Contracts for Hermes' shared YAML reader and writer."""

import gc
import io
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest

import hermes_yaml as yaml
from utils import fast_safe_load


@pytest.mark.parametrize("load", [yaml.safe_load, fast_safe_load])
def test_safe_load_accepts_existing_config_boolean_spellings(load):
    document = "flags: [on, off, yes, no, true, false]\nquoted: ['off', 'yes']\n"
    expected = {"flags": [True, False, True, False, True, False], "quoted": ["off", "yes"]}
    for stream in (document, document.encode(), io.StringIO(document), io.BytesIO(document.encode())):
        assert load(stream) == expected
    assert load("") is None


@pytest.mark.parametrize("load", [yaml.safe_load, fast_safe_load])
def test_safe_load_rejects_python_object_construction(load):
    with pytest.raises(yaml.YAMLError):
        load("!!python/object/apply:builtins.str ['must not construct']")


@pytest.mark.platforms("posix")
def test_safe_load_has_the_c_parser_where_its_wheel_ships():
    # Every YAML read (plugin manifests, config) goes through safe_load, and the pure parser
    # cost ~5 s of gateway startup on 1 vCPU. ruamel.yaml 0.18.16 only declares its C parser
    # below 3.14, so on 3.14 it exists only because pyproject.toml declares ruamel.yaml.clib.
    import platform
    import sys

    wheel_ships = sys.platform == "darwin" or (
        sys.platform == "linux" and platform.machine() in {"x86_64", "aarch64", "i686"})
    if platform.python_implementation() != "CPython" or not wheel_ships:
        pytest.skip("ruamel.yaml.clib ships no wheel for this interpreter or machine")
    import _ruamel_yaml  # the module safe_load's pure=False parser binds to


def test_safe_dump_preserves_data_and_readable_block_layout():
    data = {"z": [{"mode": "off", "choice": "y", "label": "こんにちは 🦀"}], "a": "yes"}
    text = yaml.safe_dump(data, sort_keys=False)
    assert yaml.safe_load(text) == data
    assert text.startswith("z:\n  - ")
    assert "こんにちは 🦀" in text
    stream = io.StringIO()
    assert yaml.safe_dump(data, stream, sort_keys=False) is None
    assert stream.getvalue() == text
    with pytest.raises(yaml.YAMLError):
        yaml.safe_dump({"object": object()})


def test_safe_dump_honors_the_options_used_by_callers():
    data = {"zebra": {"zed": 1, "alpha": 2}, "alpha": "hé"}
    for sort_keys in (False, True):
        loaded = yaml.safe_load(yaml.safe_dump(data, sort_keys=sort_keys))
        assert list(loaded) == (sorted(data) if sort_keys else list(data))
        assert list(loaded["zebra"]) == (sorted(data["zebra"]) if sort_keys else list(data["zebra"]))
    escaped = yaml.safe_dump(data, allow_unicode=False)
    assert "hé" not in escaped
    assert yaml.safe_load(escaped) == data
    flow = yaml.safe_dump(data, default_flow_style=True, width=100000)
    assert flow.startswith("{") and len(flow.splitlines()) == 1
    assert yaml.safe_load(flow) == data


def test_roundtrip_preserves_comments_quotes_and_scalar_types():
    editor = yaml.roundtrip_yaml()
    original = '# keep this\nname: "hello 🦀"  # note\nflag: off\n'
    data = editor.load(original)
    assert data["flag"] is False
    data["mode"] = "off"
    stream = io.StringIO()
    editor.dump(data, stream)
    text = stream.getvalue()
    assert text.startswith('# keep this\nname: "hello 🦀"  # note\n')
    assert yaml.safe_load(text) == {"name": "hello 🦀", "flag": False, "mode": "off"}


def test_native_yaml11_scalars_and_duplicate_key_policy():
    for load in (yaml.safe_load, fast_safe_load, yaml.roundtrip_yaml().load):
        assert load("[y, n, Y, N, 'y', 'n']") == [True, False, True, False, "y", "n"]
        with pytest.raises(yaml.YAMLError):
            load("model: first\nmodel: second\n")
    # Merge keys override defaults, not duplicates in the mapping itself.
    merged = yaml.safe_load("defaults: &defaults {enabled: true}\nlocal: {<<: *defaults, enabled: false}\n")
    assert merged["local"]["enabled"] is False


def test_parallel_calls_do_not_share_parser_or_emitter_state():
    def roundtrip(index):
        data = {"index": index, "words": ["yes", "no", "on", "off", "y", "n"]}
        text = yaml.safe_dump(data, sort_keys=bool(index % 2))
        assert yaml.safe_load(text) == data
        assert yaml.roundtrip_yaml().load(text) == data
        return data

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert [data["index"] for data in pool.map(roundtrip, range(32))] == list(range(32))
    # A failed parse/dump must not poison the next operation.
    with pytest.raises(yaml.YAMLError):
        yaml.safe_load("key: [unterminated")
    with pytest.raises(yaml.YAMLError):
        yaml.safe_dump(object())
    assert yaml.safe_load(yaml.safe_dump({"healthy": True})) == {"healthy": True}


@pytest.mark.parametrize("pure", [False, True])
def test_the_loader_graph_does_not_outlive_the_parse(monkeypatch, pure):
    """A gateway re-reads profile configs hundreds of times a minute (#159451). ruamel parks the loader on
    ``yaml._scanner`` and makes it reference itself, so refcounting alone never frees it: the loader, the
    document text and its libyaml buffers would survive until the next gen-2 cyclic collection. GC stays off
    here, so a loader that is still alive after ``_load`` returns is exactly the leak."""
    loaders = []

    class _Recording(yaml._BuiltinYAML):
        def load(self, stream):
            try:
                return super().load(stream)
            finally:
                loaders.append(weakref.ref(self._scanner))

    monkeypatch.setattr(yaml, "_BuiltinYAML", _Recording)
    gc.collect()
    gc.disable()
    try:
        for _ in range(10):
            loaders.clear()
            assert yaml._load("key: value\n", pure=pure) == {"key": "value"}
            assert len(loaders) == 1 and loaders[0]() is None, "the loader still pins the document text"
    finally:
        gc.enable()


@pytest.mark.parametrize("pure", [False, True])
def test_a_released_instance_can_load_again(pure):
    """The release deletes the loader attributes rather than nulling them, so the lazy properties rebuild and a
    caller that keeps its YAML instance keeps working."""
    instance = yaml.YAML(typ="safe", pure=pure)
    instance.version = (1, 1)
    assert instance.load("one: 1\n") == {"one": 1}
    yaml._release_loader(instance)
    assert instance.load("two: 2\n") == {"two": 2}


@pytest.mark.parametrize("opening", [
    "a:   # note\n",
    "a:   # note\n  # more\n",
    "a:\n  # describe the entries\n",
    "a:\n\n",
    "top:\n  a:   # note\n",
], ids=["key-comment", "key-comment-and-line", "comment-line", "blank-line", "nested"])
def test_roundtrip_dump_keeps_items_after_an_empty_mapping_apart(opening):
    """Stock ruamel leaves ``no_newline`` set after an empty ``{}`` that opens a commented block
    list, so a no-op save fused the next two items: ``[{}, False, 1]`` reloaded as
    ``[{}, 'false - 1']`` with no error anywhere."""
    indent = "    " if opening.startswith("top") else "  "
    original = f"{opening}{indent}- {{}}\n{indent}- false\n{indent}- 1\nz: 2\n"
    editor = yaml.roundtrip_yaml()
    stream = io.StringIO()
    editor.dump(editor.load(original), stream)
    assert stream.getvalue() == original
    assert yaml.safe_load(stream.getvalue()) == yaml.safe_load(original)


@pytest.mark.parametrize("empty", [
    lambda doc: doc["sec"].pop("only"),
    lambda doc: doc.__setitem__("sec", {}),
    lambda doc: doc.__setitem__("sec", []),
], ids=["key-removed-in-place", "fresh-mapping", "fresh-list"])
def test_comment_lines_above_an_emptied_value_stay_after_it(empty):
    """#164823: every round-trip writer (config migrations, ``config set``/``unset``, the plugin
    selection rewrite in ``pm``) dumped the lines above a section's first entry, then the emptied
    section's ``{}`` at column 0, and the next start could not read config.yaml."""
    above = "  # backend: x      # strategy\n                     # continued\n\n  #   more\n"
    editor = yaml.roundtrip_yaml()
    doc = editor.load(f"sec:\n{above}  only: 1          # own\n  # after: 2\n# banner\nz: 1\n")
    empty(doc)
    stream = io.StringIO()
    editor.dump(doc, stream)
    text = stream.getvalue()
    assert yaml.safe_load(text)["z"] == 1 and not yaml.safe_load(text)["sec"]
    assert text.startswith(("sec: {}\n" + above, "sec: []\n" + above))


def test_parsing_and_dumping_never_scan_the_ruamel_install_dir(monkeypatch):
    """Ruamel looks for add-on types on disk in every constructor; only built-in types are used here."""
    import glob
    from io import StringIO

    import hermes_yaml

    from ruamel.yaml import YAML
    assert hermes_yaml.YAML is YAML  # External callers retain plug-in discovery.
    scans = []
    real_glob = glob.glob
    monkeypatch.setattr(glob, "glob", lambda *a, **kw: scans.append(a) or real_glob(*a, **kw))
    assert hermes_yaml.safe_load("a: [1, on]") == {"a": [1, True]}
    assert hermes_yaml.safe_load("[{url: http://h}]") == [{"url": "http://h"}]  # C rejection, re-read pure
    assert hermes_yaml.text_load("v: 1.10") == {"v": "1.10"}
    assert hermes_yaml.safe_dump({"a": "off"}) == "a: 'off'\n"
    out = StringIO()
    editor = hermes_yaml.roundtrip_yaml()
    editor.dump(editor.load("a: 1  # keep\n"), out)
    assert out.getvalue() == "a: 1  # keep\n"
    assert scans == []


def test_the_same_settings_text_is_parsed_once_and_an_edit_is_always_seen(tmp_path, monkeypatch):
    """A gateway start reads each served agent's config.yaml dozens of times. Counted in documents parsed."""
    import os

    from hermes_cli.config_backend import read_config_doc

    parsed = []
    real = yaml._load
    monkeypatch.setattr(yaml, "_load", lambda document, *, pure: parsed.append(document) or real(document, pure=pure))
    text = "probe: once-per-text\nplugins: &p {enabled: [aaa]}\nagain: *p\nday: 2026-12-26\n"
    homes = [tmp_path / "one", tmp_path / "two"]
    for home in homes:
        home.mkdir()
        (home / "config.yaml").write_text(text, encoding="utf-8")

    first = read_config_doc(homes[0] / "config.yaml")
    first["plugins"]["enabled"].append("mine")  # a reader owns what it got
    docs = [read_config_doc(home / "config.yaml") for home in homes for _ in range(5)]
    assert all(doc == real(text, pure=False) and doc["again"] is doc["plugins"] for doc in docs)
    assert len(parsed) == 1

    edited = homes[0] / "config.yaml"  # same size and same time stamp: only the text differs
    stamp = edited.stat().st_mtime_ns
    edited.write_text(text.replace("aaa", "bbb"), encoding="utf-8")
    os.utime(edited, ns=(stamp, stamp))
    assert read_config_doc(edited)["plugins"] == {"enabled": ["bbb"]}
    assert read_config_doc(homes[1] / "config.yaml")["plugins"] == {"enabled": ["aaa"]}


def test_text_load_keeps_spelling_and_reads_what_only_the_pure_parser_accepts():
    assert yaml.text_load("version: 1.10\nport: 0x10\nflag: yes\n") == {"version": "1.10", "port": "0x10", "flag": "yes"}
    # libyaml rejects this flow mapping; the pure parser defines what parses, as for safe_load.
    assert yaml.text_load("[{url: http://h}]") == [{"url": "http://h"}]
