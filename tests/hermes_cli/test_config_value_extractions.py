"""Pure value functions extracted for the config observer, and the writer wrappers that keep their
emission unchanged.

``expand_env_refs`` and ``normalize_model_section`` report notes through a callback instead of a
logger, ``overlay_managed_layer`` is the managed overlay without I/O. The writer's
``_expand_env_vars`` / ``_normalize_root_model_keys`` still log the same text with the same dedup.
"""
from __future__ import annotations

import logging

from hermes_cli import config_providers
from hermes_cli.config_env_refs import EnvRefNote, expand_env_refs
from hermes_cli.config_model_section import normalize_model_section
from hermes_cli.managed_scope import overlay_managed_layer
from tests.hermes_cli.config_observer.effects import EffectTrap


def test_expand_env_refs_reports_notes_without_logging():
    notes: list[EnvRefNote] = []
    lookup = {"SET_ONE": "value"}.get
    doc = {"a": "${SET_ONE}", "b": ["${env:UNSET_TWO}", "${UNSET_BARE}"], "c": "${vault:x/y}", "d": 3,
           "e": ("${SET_ONE}",)}
    with EffectTrap() as trap:
        out = expand_env_refs(doc, lookup, notes.append)
    assert trap.events == []
    assert out == {"a": "value", "b": ["${env:UNSET_TWO}", "${UNSET_BARE}"], "c": "${vault:x/y}", "d": 3,
                   "e": ("${SET_ONE}",)}  # tuples are left alone, as before
    assert [(n.kind, n.raw) for n in notes] == [
        ("unset", "${env:UNSET_TWO}"), ("unset_bare", "${UNSET_BARE}"), ("non_env_source", "${vault:x/y}")]


def test_writer_expansion_logs_exactly_as_before(caplog, monkeypatch):
    from hermes_cli.config import _expand_env_vars
    monkeypatch.delenv("UNSET_TWO", raising=False)
    with caplog.at_level(logging.WARNING, logger="hermes_cli.config"):
        _expand_env_vars({"b": "${env:UNSET_TWO}", "c": "${vault:x/y}", "z": "${UNSET_BARE_Z}"})
    messages = [r.getMessage() for r in caplog.records if r.name == "hermes_cli.config"]
    assert messages == [
        "Config ref '${env:UNSET_TWO}': UNSET_TWO is not set (check ~/.hermes/.env); keeping the literal placeholder",
        "Config ref '${vault:x/y}' uses source 'vault' which is not resolvable in config.yaml — external secret "
        "sources inject env vars at startup, so reference the variable as ${env:NAME} instead",
    ]


def test_normalize_model_section_reports_discards_without_logging(monkeypatch):
    monkeypatch.setattr(config_providers, "_PROVIDER_NORMALIZE_WARNED", set())
    discarded: list[tuple[str, str]] = []
    with EffectTrap() as trap:
        out = normalize_model_section({"model": {"default": {"model": "m", "provider": "p", "junk": 1}}},
                                      lambda key, extra: discarded.append((key, extra)))
    assert trap.events == [] and config_providers._PROVIDER_NORMALIZE_WARNED == set()
    assert out["model"] == {"default": "m", "provider": "p"} and discarded == [("default", "junk")]


def test_writer_model_canon_still_warns_once_per_path(caplog, monkeypatch):
    from hermes_cli.config import _normalize_root_model_keys
    monkeypatch.setattr(config_providers, "_PROVIDER_NORMALIZE_WARNED", set())
    with caplog.at_level(logging.WARNING):
        for _ in range(2):
            _normalize_root_model_keys({"model": {"default": {"model": "m", "junk": 1}}})
    assert caplog.text.count("unsupported model.default.junk is discarded") == 1


def test_writer_model_canon_dedups_per_discarded_path_not_per_model_key(caplog, monkeypatch):
    from hermes_cli.config import _normalize_root_model_keys
    monkeypatch.setattr(config_providers, "_PROVIDER_NORMALIZE_WARNED", set())
    with caplog.at_level(logging.WARNING):
        _normalize_root_model_keys({"model": {"default": {"model": "m", "junk": 1, "other": 2}}})
        _normalize_root_model_keys({"model": {"default": {"model": "m", "third": 3}}})
    for extra in ("junk", "other", "third"):
        assert caplog.text.count(f"unsupported model.default.{extra} is discarded") == 1


def test_overlay_managed_layer_is_the_managed_merge_without_io():
    user = {"model": "user/model", "terminal": {"backend": "docker", "cwd": "/u"}, "section": {"a": 1}}
    managed = {"model": {"provider": "managed"}, "terminal": {"backend": "local"}, "section": None}
    with EffectTrap() as trap:
        merged = overlay_managed_layer(user, managed)
    assert trap.events == []
    assert merged == {"model": {"default": "user/model", "provider": "managed"},
                      "terminal": {"backend": "local", "cwd": "/u"}, "section": {"a": 1}}
    assert user["terminal"]["backend"] == "docker"  # inputs are not mutated
