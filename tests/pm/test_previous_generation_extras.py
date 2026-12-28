"""A rebuilt PM generation keeps the extras the generation it replaces held (#96180).

The recorded selection can be narrower than the environment it names: an SDK the operator put back
by hand after an update dropped it, or a ledger an interrupted migration wrote short. The next sync
replaces that environment, so an extra present there and missing from the ledger is gone for good
while the update reports success (Telegram cron delivery then fails on ``python-telegram-bot``).
"""
from __future__ import annotations

import json
import shutil

from pm.environments import install_state_dir, runtime_facts_path, site_packages
from pm.lock import Facts
import pytest

from tests.hermes_cli import test_first_generation_carries_legacy_extras as _legacy


# The pre-PM carry suite's tree and real PM sync wiring, past its migration.
legacy_tree = pytest.fixture(_legacy.legacy_tree.__wrapped__)


# Real-shaped extras: an SDK extra names its package; ``vision`` is the empty alias it is upstream.
PYPROJECT = (
    '[project]\nname="hermes-agent"\nversion="1"\ndependencies=["Pillow==12.0.0"]\n'
    '[project.optional-dependencies]\nall=[]\ntelegram=["python-telegram-bot==22.8"]\n'
    'discord=["discord.py==2.6.4"]\nfal=["fal-client==0.14.1"]\nslack=["slack-sdk==3.45.0"]\nvision=[]\n')


def _committed(root, *anchors, recorded):
    shutil.rmtree(root / "venv")  # past the migration: only PM generations remain
    (root / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")
    venv = install_state_dir(root) / "environments" / "previous" / "venv"
    venv.mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = fixture\n")
    site = site_packages(venv)
    site.mkdir(parents=True)
    for anchor in anchors:
        (site / anchor).mkdir()
    Facts(runtime_facts_path(root)).record_state("venv", "stamp:old", recorded, environment=venv)


def _recorded(root):
    return (Facts(runtime_facts_path(root)).get("venv") or {}).get("extras")


def test_a_sync_keeps_an_extra_the_committed_generation_held(legacy_tree):
    import pm

    _committed(legacy_tree, "telegram", "fal_client", recorded=["all"])

    pm.sync_venv(["slack"], explicit=True)

    assert {"all", "telegram", "fal", "slack"} <= set(_recorded(legacy_tree) or ()), _recorded(legacy_tree)


def test_a_dropped_extra_is_not_carried_back_from_the_committed_generation(legacy_tree):
    import pm
    from pm.extras import record_declined_extras

    _committed(legacy_tree, "telegram", recorded=["all"])
    record_declined_extras(add=["telegram"], project_root=legacy_tree)

    pm.sync_venv(["slack"], explicit=True)

    assert "telegram" not in set(_recorded(legacy_tree) or ()), _recorded(legacy_tree)


def test_a_ledger_that_matches_its_environment_is_unchanged(legacy_tree):
    import pm

    _committed(legacy_tree, "telegram", recorded=["all", "telegram"])

    pm.sync_venv(["slack"], explicit=True)

    assert sorted(_recorded(legacy_tree)) == ["all", "slack", "telegram"]
    assert json.loads(runtime_facts_path(legacy_tree).read_text())["packages"]["venv"]["extras"]


def test_an_empty_alias_whose_anchor_is_core_does_not_rebuild_a_healthy_generation(legacy_tree):
    """``vision = []`` anchors on Pillow, which is core: carrying it would change only the stamp."""
    import pm

    _committed(legacy_tree, "PIL", "telegram", recorded=["all", "telegram"])

    pm.sync_venv([], explicit=True)

    assert sorted(_recorded(legacy_tree)) == ["all", "telegram"]


@pytest.mark.platforms("windows")
def test_windows_sync_carries_plain_matrix_from_an_incomplete_ledger(legacy_tree):
    """#173005: PM must keep the installed SDK even if the ledger only records [all]."""
    from pathlib import Path

    import pm

    _committed(legacy_tree, "mautrix", "asyncpg", "aiosqlite", "markdown", "aiohttp_socks", recorded=["all"])
    # Use the real platform gates, not the fixture's ungated dependency table.
    shutil.copyfile(Path(__file__).resolve().parents[2] / "pyproject.toml", legacy_tree / "pyproject.toml")

    pm.sync_venv(["slack"], explicit=True)

    recorded = _recorded(legacy_tree)
    assert "matrix" in recorded
    assert "matrix-e2ee" not in recorded


@pytest.mark.parametrize(("held", "recorded", "kept"), [
    (["vodozemac"], ["matrix"], {"matrix-e2ee"}), (["olm"], ["matrix"], {"matrix-e2ee"}),
    (["olm"], ["matrix", "matrix-libolm"], {"matrix-libolm"}),
    (["olm", "vodozemac"], ["matrix", "matrix-libolm"], {"matrix-libolm", "matrix-e2ee"})])
def test_an_update_carries_e2ee_but_never_the_libolm_fallback(legacy_tree, held, recorded, kept):
    """#139398 moved E2EE out of [matrix]: a ledger recording only [matrix] must not drop it. Every
    E2EE venv from before vodozemac holds python-olm, which must not read as the [matrix-libolm]
    fallback (each update would compile libolm again) but as [matrix-e2ee], or a bot that cannot
    install packages at connect loses encryption. A recorded [matrix-libolm] is a choice: it stays alone."""
    import tomllib
    from pathlib import Path

    import pm

    real = tomllib.loads((Path(__file__).resolve().parents[2] / "pyproject.toml").read_text(encoding="utf-8-sig"))
    names = ("matrix", "matrix-e2ee", "matrix-libolm")
    matrix = {name: real["project"]["optional-dependencies"][name] for name in names}
    _committed(legacy_tree, "mautrix", "asyncpg", "aiosqlite", "markdown", "aiohttp_socks", *held, "unpaddedbase64",
               "Crypto", "base58", recorded=["all", *recorded])
    (legacy_tree / "pyproject.toml").write_text(
        PYPROJECT + "".join(f"{name}={json.dumps(specs)}\n" for name, specs in matrix.items()), encoding="utf-8")

    pm.sync_venv(["slack"], explicit=True)

    assert set(_recorded(legacy_tree) or ()) & {"matrix-e2ee", "matrix-libolm"} == kept
