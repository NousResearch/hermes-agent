"""Known carried-cell behavior for ordinary pooled credentials."""

import json
from pathlib import Path

import pytest
from test_pool_open import execute

from hermes_upgrade import RELEASES

EARLY = RELEASES[1 : RELEASES.index("0.21.0") + 1]


@pytest.mark.parametrize("target", EARLY)
def test_locally_seeded_provider_keeps_source_reference(tmp_path: Path, target: str):
    auth = tmp_path / "auth.json"
    (tmp_path / ".env").write_text("export OPENROUTER_API_KEY=fixture-not-a-token\n", encoding="utf-8")
    src = RELEASES[RELEASES.index(target) - 1]
    result, skipped = execute(tmp_path, src, target, modeled_start=True)
    assert skipped == [False]
    assert not result.owed
    (row,) = json.loads(auth.read_bytes())["credential_pool"]["openrouter"]
    assert row["source"] == "env:OPENROUTER_API_KEY"
    assert row["base_url"] == "https://openrouter.ai/api/v1"
    assert "access_token" not in row
    assert execute(tmp_path, src, target)[1] == [True]


@pytest.mark.parametrize("target", ["0.20.5", "0.20.6"])
def test_merged_custom_lookup_begins_at_0_20_6(tmp_path: Path, target: str):
    (tmp_path / "config.yaml").write_text(
        "custom_providers: []\nproviders:\n  alpha:\n    api: https://test.invalid/v1\n"
        "    api_key: fixture-not-a-token\n",
        encoding="utf-8",
    )
    src = RELEASES[RELEASES.index(target) - 1]
    result, skipped = execute(tmp_path, src, target, modeled_start=True)
    assert not result.owed
    assert skipped == [target == "0.20.5"]
    auth = tmp_path / "auth.json"
    if target == "0.20.6":
        rows = json.loads(auth.read_bytes())["credential_pool"]["custom:alpha"]
        assert [row["source"] for row in rows] == ["config:alpha"]
    else:
        assert not auth.exists()


def test_0_21_0_seeds_new_statically_declared_provider(tmp_path: Path):
    auth = tmp_path / "auth.json"
    (tmp_path / ".env").write_text("TOKENPLAN_API_KEY=fixture-not-a-token\n", encoding="utf-8")
    assert execute(tmp_path, "0.20.5", "0.20.6")[1] == [True]
    result, skipped = execute(tmp_path, "0.20.6", "0.21.0", modeled_start=True)
    assert skipped == [False]
    assert not result.owed
    (row,) = json.loads(auth.read_bytes())["credential_pool"]["tencent-tokenplan"]
    assert row["source"] == "env:TOKENPLAN_API_KEY"
    assert row["base_url"] == "https://api.lkeap.cloud.tencent.com/plan/anthropic"
    assert "access_token" not in row
    assert execute(tmp_path, "0.20.6", "0.21.0")[1] == [True]
