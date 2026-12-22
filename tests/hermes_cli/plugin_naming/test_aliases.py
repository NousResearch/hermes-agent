"""The alias declaration of a manifest or catalog entry, and which plugin an alias means."""

from __future__ import annotations

import datetime

import hermes_yaml as yaml
import pytest

from hermes_cli.plugin_naming import (
    NamedPackage, PluginAliases, alias_use, find_by_alias, parse_catalog_aliases, parse_native_aliases,
    parse_portable_aliases,
)


def _native(text: str):
    return parse_native_aliases(yaml.safe_load(text), as_written=yaml.text_load(text))


def test_a_manifest_without_the_field_declares_nothing_and_has_no_finding():
    for parsed in (parse_native_aliases({"name": "x"}), parse_portable_aliases({"name": "x"}),
                   parse_portable_aliases({"name": "x", "extensions": {"com.nousresearch.hermes": {}}})):
        assert parsed.aliases == PluginAliases() and parsed.findings == ()
    assert parse_catalog_aliases({"name": "x"}, where="x.yaml") == ((), ())


def test_native_and_portable_manifests_declare_the_same_mapping():
    declared = {"names": ["foo.bar", "Old-Name"], "desktop_ids": ["accent"]}
    expected = PluginAliases(("foo.bar", "Old-Name"), ("accent",))
    native = parse_native_aliases({"name": "foo-bar", "aliases": declared})
    portable = parse_portable_aliases(
        {"name": "foo-bar", "extensions": {"com.nousresearch.hermes": {"aliases": declared}}})
    assert native.aliases == portable.aliases == expected
    assert native.findings == portable.findings == ()


@pytest.mark.parametrize("written, read_as", [("on", "True"), ("001", "1"), ("2048", "2048"), ("1.10", "1.1")])
def test_an_unquoted_scalar_is_refused_and_quoted_back_as_the_author_wrote_it(written, read_as):
    parsed = _native(f"name: x\naliases: {{names: [{written}, kept]}}\n")
    assert parsed.aliases.names == ("kept",)
    [finding] = parsed.findings
    assert (finding.code, finding.field, finding.value) == ("not-a-string", "aliases.names", written)
    assert read_as in finding.message and f'Put it in quotes: "{written}"' in finding.message
    assert _native(f"name: x\naliases: {{names: ['{written}']}}\n").aliases.names == (written,)


@pytest.mark.parametrize("value", [None, True, 7, datetime.date(2026, 1, 2)])
def test_a_non_text_item_is_refused_without_the_source_text_too(value):
    parsed = parse_native_aliases({"name": "x", "aliases": {"names": [value]}})
    assert parsed.aliases.names == () and [f.code for f in parsed.findings] == ["not-a-string"]


@pytest.mark.parametrize("written, quoted", [("2048", '"2048"'), ("on", '"on"'), ("001", '"001"'),
                                             ("2026-01-02", '"2026-01-02"')])
def test_a_manifest_whose_name_is_not_text_declares_no_alias(written, quoted):
    parsed = _native(f"name: {written}\naliases: {{names: [old, 7], desktop_ids: [accent]}}\n")
    assert parsed.aliases == PluginAliases()
    [finding] = parsed.findings
    assert (finding.code, finding.field) == ("not-a-string", "name") and quoted in finding.message
    assert _native(f"name: {written}\n").findings == ()  # without the field nothing changes
    data = {"name": 7, "extensions": {"com.nousresearch.hermes": {"aliases": {"names": ["old"]}}}}
    assert parse_portable_aliases(data).aliases == PluginAliases()


@pytest.mark.parametrize("written", ["", "~", "''"])
def test_a_name_without_a_value_is_reported_as_empty(written):
    parsed = _native(f"name: {written}\naliases: {{names: [old]}}\n")
    assert parsed.aliases == PluginAliases()
    [finding] = parsed.findings
    assert (finding.code, finding.field) == ("not-a-string", "name")
    assert finding.message == "plugin.yaml: name '' is empty. Give the plugin a name"


def test_a_manifest_without_a_name_goes_by_its_folder_and_keeps_its_aliases():
    assert _native("aliases: {names: [old]}\n").aliases.names == ("old",)


@pytest.mark.parametrize("raw", [None, "old", ["old"], 3, {"names": "old"}, {"names": None}, {"desktop_ids": {"a": 1}},
                                 {"names": [["old"]]}, {"desktop_id": ["old"]}])
def test_another_shape_is_a_finding_and_declares_nothing(raw):
    parsed = parse_native_aliases({"name": "x", "aliases": raw})
    assert parsed.aliases == PluginAliases()
    assert [f.code for f in parsed.findings] == ["alias-shape"]
    assert parsed.findings[0].message.startswith(
        "plugin.yaml: aliases must be a mapping with the lists 'names' and 'desktop_ids', got ")


def test_an_unknown_key_does_not_cost_the_valid_lists():
    parsed = parse_native_aliases({"name": "x", "aliases": {"names": ["old"], "nmaes": ["older"]}})
    assert parsed.aliases.names == ("old",) and [f.code for f in parsed.findings] == ["alias-shape"]


@pytest.mark.parametrize("key, good, bad", [
    ("names", ["a", "A.b_c-1", "_x", "-x", "x" * 64], ["", "a b", "a/b", "a..b", ".a", "a\n", " a", "x" * 65, "é"]),
    ("desktop_ids", ["a", "A.b_c", "a_", "x" * 128], ["", "-a", "_a", "a.", "a/b", "a\n", "x" * 129]),
])
def test_the_whole_item_has_to_fit_the_grammar(key, good, bad):
    parsed = parse_native_aliases({"name": "own", "aliases": {key: good}})
    assert getattr(parsed.aliases, key) == tuple(good) and parsed.findings == ()
    parsed = parse_native_aliases({"name": "own", "aliases": {key: bad}})
    assert getattr(parsed.aliases, key) == ()
    assert [(f.code, f.value) for f in parsed.findings] == [("alias-format", value) for value in bad]


def test_items_past_the_sixteenth_do_not_count():
    names = [f"old-{i}" for i in range(18)]
    parsed = parse_native_aliases({"name": "x", "aliases": {"names": names}})
    assert parsed.aliases.names == tuple(names[:16]) and [f.code for f in parsed.findings] == ["alias-format"]


def test_the_own_name_and_a_repeated_item_are_redundant():
    parsed = parse_native_aliases({"name": "x", "aliases": {"names": ["x", "old", "old"], "desktop_ids": ["x"]}})
    assert parsed.aliases == PluginAliases(("old",), ())
    assert [(f.code, f.field, f.value) for f in parsed.findings] == [
        ("alias-redundant", "aliases.names", "x"), ("alias-redundant", "aliases.names", "old"),
        ("alias-redundant", "aliases.desktop_ids", "x")]


def test_a_finding_does_not_name_a_list_position():
    """Tools compare findings of two versions of a file: another order of the same items is no new finding."""
    def codes(names):
        parsed = parse_native_aliases({"name": "x", "aliases": {"names": names}})
        return {(f.code, f.field, f.value) for f in parsed.findings}
    items = ["a b", "x", "ok", 5]
    assert codes(items) == codes(items[::-1])


def test_a_catalog_entry_lists_catalog_names():
    names, findings = parse_catalog_aliases(
        {"name": "memory-wiki", "aliases": ["hermes-memory-wiki", "Old.Name", "memory-wiki", 7]}, where="memory-wiki.yaml")
    assert names == ("hermes-memory-wiki",)
    assert [f.code for f in findings] == ["alias-format", "alias-redundant", "not-a-string"]
    assert all(f.message.startswith("memory-wiki.yaml: ") for f in findings)
    names, [finding] = parse_catalog_aliases({"name": "x", "aliases": {"names": ["old"]}}, where="x.yaml")
    assert names == () and finding.message == "x.yaml: aliases must be a list of catalog names, got mapping"


def _package(key: str, *aliases: str, name: str = "", accepted: tuple[str, ...] = ()) -> NamedPackage:
    return NamedPackage(key, name or key, frozenset({key, name or key, *accepted}), PluginAliases(aliases))


def test_what_an_alias_may_do_depends_on_who_else_has_the_name():
    uses = alias_use([
        _package("a", "one-owner", "other-key", "other-folder", "shared"),
        _package("b", "shared"),
        _package("other-key"),
        _package("team/c", name="c", accepted=("other-folder",)),
    ])
    assert uses["a"].allow == {"one-owner"}
    assert uses["a"].deny == {"one-owner", "other-folder", "shared"}
    assert uses["a"].contested == {"other-folder": ("a", "team/c"), "shared": ("a", "b")}
    assert uses["b"].allow == set() and uses["b"].deny == {"shared"}
    assert "other-key" not in uses and "team/c" not in uses


def test_an_alias_equal_to_the_own_name_is_ignored_and_one_equal_to_the_own_folder_is_not():
    uses = alias_use([_package("image_gen/fal", "fal", "fal-image", name="fal-image", accepted=("fal",))])
    assert uses["image_gen/fal"].allow == uses["image_gen/fal"].deny == {"fal"}


def test_find_by_alias_returns_every_declarer_and_never_shadows_a_key():
    packages = [_package("b", "old", "c"), _package("a", "old", "only-a"), _package("c")]
    assert find_by_alias("old", packages) == ("a", "b")
    assert find_by_alias("only-a", packages) == ("a",)
    assert find_by_alias("c", packages) == () == find_by_alias("nothing", packages)
