"""Tests for inventory._apply_model_displays — the per-model friendly labels
the chat model picker shows in place of a raw model id (#44513).

The decorator is display-only: it attaches ``model_displays`` ({model id:
label}) when the provider config declares a per-model ``display_name`` /
``display`` / ``name`` under ``providers.<slug>.models.<id>``, and leaves the
row untouched otherwise so the picker's fallback-to-id stays byte-identical.
The dispatched id and the row's ``models`` list never change.
"""

from __future__ import annotations

import pytest

import hermes_cli.inventory as inv


def _config(**providers):
    return {"providers": providers}


def test_display_name_label_is_attached():
    """The motivating case: a local model addressed as ``local/<tag>`` shows a
    friendly label while the dispatched id stays the standard one."""
    rows = [{"slug": "llm-matrix", "models": ["local/gpt-oss:20b-reasoning"]}]
    config = _config(
        **{
            "llm-matrix": {
                "models": {"local/gpt-oss:20b-reasoning": {"display_name": "gpt-oss:20b — reasoning"}}
            }
        }
    )

    inv._apply_model_displays(rows, metadata_config=config)

    assert rows[0]["model_displays"] == {"local/gpt-oss:20b-reasoning": "gpt-oss:20b — reasoning"}
    # display-only: the dispatched id list is untouched.
    assert rows[0]["models"] == ["local/gpt-oss:20b-reasoning"]


def test_field_precedence_display_name_then_display_then_name():
    rows = [{"slug": "p", "models": ["a", "b", "c"]}]
    config = _config(
        p={
            "models": {
                "a": {"display_name": "A label", "display": "A display", "name": "A name"},
                "b": {"display": "B display", "name": "B name"},
                "c": {"name": "C name"},
            }
        }
    )

    inv._apply_model_displays(rows, metadata_config=config)

    assert rows[0]["model_displays"] == {"a": "A label", "b": "B display", "c": "C name"}


def test_blank_labels_are_ignored():
    rows = [{"slug": "p", "models": ["a", "b"]}]
    config = _config(p={"models": {"a": {"display_name": "   "}, "b": {"display": " B "}}})

    inv._apply_model_displays(rows, metadata_config=config)

    assert rows[0]["model_displays"] == {"b": "B"}


def test_row_without_config_gets_no_field():
    """Back-compat: every catalog entry that lacks the config field keeps the
    picker's fallback-to-id behavior — the row carries no ``model_displays``."""
    rows = [{"slug": "p", "models": ["a"]}]
    config = _config(q={"models": {"a": {"display_name": "Q"}}})

    inv._apply_model_displays(rows, metadata_config=config)

    assert "model_displays" not in rows[0]


def test_row_without_models_section_gets_no_field():
    rows = [{"slug": "p", "models": ["a"]}]

    inv._apply_model_displays(rows, metadata_config=_config(p={"api_url": "http://x"}))

    assert "model_displays" not in rows[0]


def test_moa_row_is_skipped():
    """MoA "models" are user preset labels, not catalog ids."""
    rows = [{"slug": "moa", "models": ["review"]}]
    config = _config(moa={"models": {"review": {"display_name": "Review"}}})

    inv._apply_model_displays(rows, metadata_config=config)

    assert "model_displays" not in rows[0]


def test_empty_config_is_a_noop():
    rows = [{"slug": "p", "models": ["a"]}]

    inv._apply_model_displays(rows, metadata_config={})
    inv._apply_model_displays(rows, metadata_config={"providers": "not-a-dict"})

    assert "model_displays" not in rows[0]


def test_missing_config_falls_back_to_readonly_load(monkeypatch):
    """Without a snapshot the decorator loads the read-only config itself and
    must never raise on a broken read (the picker opens regardless)."""
    import hermes_cli.config as config_mod

    monkeypatch.setattr(
        config_mod,
        "load_config_readonly",
        lambda: _config(p={"models": {"a": {"display": "A"}}}),
    )
    rows = [{"slug": "p", "models": ["a"]}]

    inv._apply_model_displays(rows)

    assert rows[0]["model_displays"] == {"a": "A"}

    def _boom():
        raise RuntimeError("unreadable config")

    monkeypatch.setattr(config_mod, "load_config_readonly", _boom)
    rows2 = [{"slug": "p", "models": ["a"]}]

    inv._apply_model_displays(rows2)

    assert "model_displays" not in rows2[0]


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def test_full_payload_carries_model_displays(hermes_home):
    """Through the REAL payload builder — the shape the desktop picker eats: a
    staged local model whose config declares ``display_name`` reaches the
    ``model_displays`` field of its provider row."""
    from hermes_cli.inventory import build_models_payload, load_picker_context

    mdir = hermes_home / "models"
    mdir.mkdir()
    (mdir / "Local-Model-X.gguf").write_bytes(b"GGUF" + b"\x00" * 64)
    (hermes_home / "config.yaml").write_text(
        "providers:\n"
        "  llamacpp:\n"
        "    models:\n"
        "      Local-Model-X:\n"
        "        display_name: Local Model X — friendly\n",
        encoding="utf-8",
    )

    payload = build_models_payload(
        load_picker_context(),
        probe_custom_providers=False,
        probe_current_custom_provider=False,
    )
    slugs = [p["slug"] for p in payload["providers"]]
    assert "llamacpp" in slugs
    row = payload["providers"][slugs.index("llamacpp")]

    assert row["models"] == ["Local-Model-X"]  # dispatched ids untouched
    assert row["model_displays"] == {"Local-Model-X": "Local Model X — friendly"}