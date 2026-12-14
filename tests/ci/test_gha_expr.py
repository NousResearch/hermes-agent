"""The workflow expression evaluator models format() and object filters as Actions does."""
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from tests.ci import _gha_expr as gha

DOCKER = Path(__file__).resolve().parents[2] / ".github/workflows/docker.yml"


def test_format_substitutes_positional_values():
    assert gha.evaluate("format('Hello {0} {1} {2}', 'Mona', 'the', 'Octocat')", {}) == "Hello Mona the Octocat"
    assert gha.evaluate("format('{1}-{0}-{1}', 'a', 'b')", {}) == "b-a-b"


def test_format_unescapes_doubled_braces():
    assert gha.evaluate("format('{{Hello {0} {1} {2}!}}', 'Mona', 'the', 'Octocat')", {}) == "{Hello Mona the Octocat!}"
    assert gha.evaluate("format('{{0}} {{{0}}}', 'a')", {}) == "{0} {a}"


def test_format_stringifies_values_as_expressions_render_them():
    ctx = {"github": {"event": {"pull_request": {"number": 7}}}}
    assert gha.evaluate("format('{0}|{1}|{2}|{3}', true, null, 7, github.event.pull_request.number)", ctx) == "true||7|7"


def test_format_refuses_an_index_past_its_values():
    with pytest.raises(gha.Unsupported):
        gha.evaluate("format('{0}-{1}', 'a')", {})


def test_filter_selects_a_property_across_a_list_of_objects():
    ctx = {"fruits": [{"name": "apple", "quantity": 1}, {"name": "orange", "quantity": 2},
                      {"name": "pear", "quantity": 1}]}
    assert gha.evaluate("fruits.*.name", ctx) == ["apple", "orange", "pear"]
    assert gha.evaluate("fruits.*", ctx) == ctx["fruits"]


def test_filter_selects_a_property_across_an_objects_values():
    ctx = {"vegetables": {
        "scallions": {"colors": ["green", "white", "red"], "ediblePortions": ["roots", "stalks"]},
        "beets": {"colors": ["purple", "red"], "ediblePortions": ["roots", "stems", "leaves"]},
        "artichokes": {"colors": ["green", "purple"], "ediblePortions": ["hearts", "stems", "leaves"]},
    }}
    portions = gha.evaluate("vegetables.*.ediblePortions", ctx)
    assert sorted(portions) == sorted([["roots", "stalks"], ["roots", "stems", "leaves"],
                                       ["hearts", "stems", "leaves"]])


def test_filter_skips_items_that_are_not_objects():
    ctx = {"items": ["rename", 3, None, True, ["name"], {"name": "kept"}]}
    assert gha.evaluate("items.*.name", ctx) == ["kept"]


def test_filter_skips_objects_without_the_property():
    ctx = {"items": [{"name": "a"}, {"other": 1}, {"name": None}, {}]}
    assert gha.evaluate("items.*.name", ctx) == ["a", None]
    assert gha.evaluate("contains(items.*.other, '')", {"items": [{"other": "x"}, {}]}) is False


@pytest.mark.parametrize("expr", ["vegetables.*.*", "vegetables.*.colors.*", "vegetables.*.*.name"])
def test_filter_refuses_a_second_wildcard(expr):
    ctx = {"vegetables": {"beets": {"colors": ["red"]}, "kale": {"colors": [{"name": "green"}]}}}
    with pytest.raises(gha.Unsupported):
        gha.evaluate(expr, ctx)


def test_contains_finds_an_item_in_a_filtered_list():
    ctx = {"github": {"event": {"pull_request": {"labels": [{"name": "bug"}, {"name": "preview-image"}]}}}}
    assert gha.evaluate("contains(github.event.pull_request.labels.*.name, 'PREVIEW-image')", ctx) is True
    assert gha.evaluate("contains(github.event.pull_request.labels.*.name, 'preview')", ctx) is False


@pytest.mark.parametrize(("body", "expected"), [
    ("/preview", True), ("/PREVIEW", True), ("/Preview", True), (" /preview", False), ("/preview\n", False),
    ("see /preview", False), ("/preview please", False), ("https://example.com/preview/x", False), ("", False),
    (None, False),
])
def test_string_equality_ignores_case_and_nothing_else(body, expected):
    # Unlike contains(), `==` compares the whole string: no substring match and no trimming.
    ctx = {"github": {"event": {"comment": {"body": body}}}}
    assert gha.evaluate("github.event.comment.body == '/preview'", ctx) is expected


@pytest.mark.parametrize("labels", [None, "preview-image", 7, True])
def test_filter_on_a_non_collection_is_an_empty_list(labels):
    ctx = {"github": {"event": {"pull_request": {"labels": labels}}}}
    assert gha.evaluate("github.event.pull_request.labels.*.name", ctx) == []
    assert gha.evaluate("contains(github.event.pull_request.labels.*.name, 'preview-image')", ctx) is False


@pytest.mark.parametrize("template", ["{0", "0}", "{}", "{x}", "{0:D}", "}{0}"])
def test_format_refuses_a_brace_that_is_neither_escaped_nor_a_placeholder(template):
    with pytest.raises(gha.Unsupported):
        gha.evaluate(f"format('{template}', 'a')", {})


def _cache_keys() -> list:
    steps = YAML(typ="base").load(DOCKER.read_text(encoding="utf-8"))["jobs"]["build"]["steps"]
    keys = [step["with"]["cache-key"] for step in steps if "cache-key" in step.get("with", {})]
    assert keys
    return keys


@pytest.mark.parametrize(("event", "expected"), [
    ("pull_request", "hermes-agent/pr-slim-amd64"),
    ("push", ""),
])
def test_docker_yml_cache_key_renders(event, expected):
    ctx = {"github": {"event_name": event}, "inputs": {"release-phase": ""},
           "matrix": {"variant": "slim", "arch": "amd64"}}
    assert [gha.render(key, ctx) for key in _cache_keys()] == [expected] * len(_cache_keys())
