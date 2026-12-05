"""The doctor's remedies must match what each knob can actually do.

Two advisories were misleading on a large store:

* ``state.db is large — enable sessions.auto_prune`` was emitted even when auto_prune was
  already on. auto_prune only deletes ENDED sessions past retention, and its VACUUM gate
  needs ``freelist/page_count > 25%``, so on a store whose bulk is bookkeeping
  (``state_meta`` receipts, an already-compact FTS layout) neither knob bounds it. Telling an
  operator to enable what is already enabled sends them in a circle.

* a vendor-prefixed model id on a plugin-declared gateway was reported as a config mistake.
  CommandCode serves 106 ids from 22 vendors and only answers the ``vendor/model`` form, so
  the prefix is required, not a typo.
"""

import sqlite3

import pytest

from hermes_cli import doctor_state
from persistence.sqlite._schema_ddl import FTS_SQL, FTS_STORAGE_VERSION


GiB = 1024 ** 3


def _warn_rows(stats):
    return [row for row in doctor_state._render_state_db_stats(stats) if row[0] == "warn"]


class TestLargeStoreRemedy:
    """``_render_state_db_stats`` is pure formatting, so these run without a real store."""

    def _large(self, **extra):
        stats = {"logical_size_bytes": 5 * GiB, "page_count": 1_000_000, "freelist_count": 16_000}
        stats.update(extra)
        return stats

    def _cfg(self, monkeypatch, sessions):
        monkeypatch.setattr(
            "hermes_cli.config_effective.load_user_config_effective",
            lambda *a, **k: {"sessions": sessions},
        )
        monkeypatch.setattr("hermes_cli.config_backend.config_exists", lambda *a, **k: True)
        monkeypatch.setattr(doctor_state, "_DH", None, raising=False)

    def test_suggests_enabling_when_it_is_off(self, monkeypatch):
        self._cfg(monkeypatch, {"auto_prune": False})
        detail = _warn_rows(self._large())[0][2]
        assert "consider enabling sessions.auto_prune" in detail

    def test_never_suggests_enabling_what_is_already_on(self, monkeypatch):
        self._cfg(monkeypatch, {"auto_prune": True})
        detail = _warn_rows(self._large())[0][2]
        assert "consider enabling" not in detail
        assert "auto_prune is already on" in detail

    def test_says_neither_knob_bounds_a_store_with_nothing_to_reclaim(self, monkeypatch):
        # auto_prune on, but the freelist is far below the 25% the VACUUM gate needs.
        self._cfg(monkeypatch, {"auto_prune": True})
        stats = self._large(page_count=1_000_000, freelist_count=16_000)  # 1.6%
        detail = _warn_rows(stats)[0][2]
        assert "auto-VACUUM only fires above 25%" in detail
        assert "so neither bounds this store" in detail

    def test_a_reclaimable_store_points_at_the_next_vacuum(self, monkeypatch):
        self._cfg(monkeypatch, {"auto_prune": True})
        stats = self._large(page_count=1_000_000, freelist_count=400_000)  # 40%
        detail = _warn_rows(stats)[0][2]
        assert "the next prune's VACUUM reclaims the free pages" in detail
        assert "neither bounds" not in detail

    def test_an_unreadable_config_keeps_the_neutral_advice(self, monkeypatch):
        def _boom(*a, **k):
            raise RuntimeError("config unreadable")

        monkeypatch.setattr("hermes_cli.config_effective.load_user_config_effective", _boom)
        monkeypatch.setattr("hermes_cli.config_backend.config_exists", lambda *a, **k: True)
        # Fails open on the advisory only: never crashes the doctor, never claims a state.
        detail = _warn_rows(self._large())[0][2]
        assert "consider enabling sessions.auto_prune" in detail


class TestVendorSlugOnAPluginGateway:
    def test_commandcode_ids_are_accepted(self):
        from hermes_cli.doctor_config import _VENDOR_SLUG_PROVIDERS

        # A plugin-declared gateway owns its namespace: these only answer vendor-prefixed ids.
        assert "commandcode" in _VENDOR_SLUG_PROVIDERS
        assert "commandcode-anthropic" in _VENDOR_SLUG_PROVIDERS

    def test_a_non_gateway_provider_still_rejects_the_prefix(self):
        from hermes_cli.doctor_config import _VENDOR_SLUG_PROVIDERS

        # The allowance must stay scoped: a first-party provider is not an aggregator.
        assert "openai" not in _VENDOR_SLUG_PROVIDERS
        assert "anthropic" not in _VENDOR_SLUG_PROVIDERS
