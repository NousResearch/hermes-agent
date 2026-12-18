"""``gateway.media_delivery_caches`` (``all`` | ``own`` | ``none``): which cache folders the
media-delivery check trusts, read from the profile serving the turn. Every case goes through
``validate_media_delivery_path`` inside a profile's scope, with ``strict: true`` and
``trust_recent_files: false``, so the cache allowlist alone decides what is delivered."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

import hermes_yaml as yaml
from agent.runtime_scope import bind_profile_scope
from gateway.platforms import base
from gateway.platforms.base import BasePlatformAdapter

_CLOSED = {"strict": True, "trust_recent_files": False}


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A Hermes root with profiles ``a`` and ``b``; each has a cached document, ``b`` also a
    connector download and a file in a legacy ``image_cache`` folder; plus a Kanban attachment."""
    root = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr(base, "_HERMES_ROOT", root)
    for var in ("HERMES_MEDIA_DELIVERY_STRICT", "HERMES_MEDIA_TRUST_RECENT_FILES",
                "HERMES_MEDIA_ALLOW_DIRS", "HERMES_KANBAN_HOME", "HERMES_KANBAN_ATTACHMENTS_ROOT"):
        monkeypatch.delenv(var, raising=False)
    for rel in ("profiles/a/cache/documents/a.pdf", "profiles/b/cache/documents/b.pdf",
                "profiles/b/downloads/connectors/b-connector.pdf", "profiles/b/image_cache/b-legacy.png",
                "kanban/attachments/task.pdf"):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"%PDF-1.4\n")
    return root


def _write_gateway(home: Path, cfg: dict) -> None:
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(yaml.safe_dump({"gateway": cfg}), encoding="utf-8")


def _delivered(root: Path, home: Path | None, *rels: str) -> list[str]:
    """The files of ``rels`` (relative to ``root``) that delivery accepts in ``home``'s scope;
    ``None`` checks in the launch profile's scope."""
    def check() -> list[str]:
        return [rel for rel in rels if BasePlatformAdapter.validate_media_delivery_path(str(root / rel))]
    if home is None:
        return check()
    with bind_profile_scope(home, hydrate_secrets=False):
        return check()


A = "profiles/a/cache/documents/a.pdf"
B = "profiles/b/cache/documents/b.pdf"
B_CONNECTOR = "profiles/b/downloads/connectors/b-connector.pdf"
B_LEGACY = "profiles/b/image_cache/b-legacy.png"
KANBAN = "kanban/attachments/task.pdf"


@pytest.mark.parametrize("cfg", [{}, {"media_delivery_caches": "all"}])
def test_unset_or_all_trusts_every_profiles_cache_as_before(root, cfg):
    """Invariant: without the key (or with ``all``) a profile's turn may deliver from every
    profile's cache and from the Kanban attachments, exactly as before."""
    home_b = root / "profiles" / "b"
    _write_gateway(home_b, {**_CLOSED, **cfg})

    assert _delivered(root, home_b, A, B, KANBAN) == [A, B, KANBAN]


def test_own_trusts_only_the_serving_profiles_caches(root):
    """``own`` in ``b``: a turn of ``b`` delivers ``b``'s cached files but not ``a``'s, nor Kanban
    attachments (they belong to no profile), while ``a`` (key unset) keeps trusting every cache;
    switching scope a -> b -> a keeps each profile's answer."""
    home_a, home_b = root / "profiles" / "a", root / "profiles" / "b"
    _write_gateway(home_a, _CLOSED)
    _write_gateway(home_b, {**_CLOSED, "media_delivery_caches": "own"})
    every = (A, B, B_CONNECTOR, B_LEGACY, KANBAN)

    assert _delivered(root, home_a, *every) == [A, B, B_CONNECTOR, KANBAN]
    assert _delivered(root, home_b, *every) == [B, B_CONNECTOR, B_LEGACY]
    assert _delivered(root, home_a, *every) == [A, B, B_CONNECTOR, KANBAN]


def test_none_trusts_no_cache_but_still_the_allow_dirs(root):
    """``none``: no cache folder is trusted, not even the profile's own; a folder listed in
    ``media_delivery_allow_dirs`` still is."""
    home_b = root / "profiles" / "b"
    _write_gateway(home_b, {**_CLOSED, "media_delivery_caches": "none"})
    assert _delivered(root, home_b, A, B, B_CONNECTOR, KANBAN) == []

    allowed = str(home_b / "cache" / "documents")
    _write_gateway(home_b, {**_CLOSED, "media_delivery_caches": "none", "media_delivery_allow_dirs": [allowed]})
    assert _delivered(root, home_b, A, B, KANBAN) == [B]


def test_launch_profile_reads_the_key_from_its_config_without_a_bridge(root, monkeypatch):
    """Outside a routed turn the launch profile's config.yaml decides too (strict comes through
    the env bridge there): ``own`` in the default home keeps a profile's cache out."""
    monkeypatch.setenv("HERMES_MEDIA_DELIVERY_STRICT", "1")
    monkeypatch.setenv("HERMES_MEDIA_TRUST_RECENT_FILES", "0")
    _write_gateway(root, {**_CLOSED, "media_delivery_caches": "own"})
    (root / "cache" / "documents").mkdir(parents=True)
    (root / "cache" / "documents" / "root.pdf").write_bytes(b"%PDF-1.4\n")

    assert _delivered(root, None, A, KANBAN, "cache/documents/root.pdf") == ["cache/documents/root.pdf"]


def test_unknown_value_trusts_no_cache(root, caplog):
    """A value Hermes does not know takes the restrictive reading, and says so."""
    home_b = root / "profiles" / "b"
    _write_gateway(home_b, {**_CLOSED, "media_delivery_caches": "mine"})

    with caplog.at_level(logging.WARNING, logger="gateway.media_policy"):
        assert _delivered(root, home_b, A, B, KANBAN) == []
    assert "media_delivery_caches" in caplog.text


def _break_config(home: Path) -> None:
    (home / "config.yaml").write_text("gateway: [media_delivery_caches: own\n  unclosed", encoding="utf-8")


def test_config_that_never_parsed_trusts_no_cache(root, monkeypatch):
    """A config.yaml that does not parse and has no good copy to fall back on is served as Hermes'
    defaults; for this key the defaults must not stand in for the operator's choice."""
    monkeypatch.setenv("HERMES_MEDIA_DELIVERY_STRICT", "1")
    monkeypatch.setenv("HERMES_MEDIA_TRUST_RECENT_FILES", "0")
    root.mkdir(parents=True, exist_ok=True)
    _break_config(root)

    assert _delivered(root, None, A, KANBAN) == []


@pytest.mark.parametrize("good,expected", [({}, [A, KANBAN]), ({"media_delivery_caches": "own"}, [])])
def test_config_broken_after_a_good_read_keeps_its_last_good_value(root, monkeypatch, good, expected):
    """A config.yaml that stops parsing is served as its last good copy, and the key keeps that
    copy's value: unset stays ``all`` (as before), ``own`` stays ``own``."""
    monkeypatch.setenv("HERMES_MEDIA_DELIVERY_STRICT", "1")
    monkeypatch.setenv("HERMES_MEDIA_TRUST_RECENT_FILES", "0")
    _write_gateway(root, {**_CLOSED, **good})
    assert _delivered(root, None, A, KANBAN) == expected
    _break_config(root)

    assert _delivered(root, None, A, KANBAN) == expected
