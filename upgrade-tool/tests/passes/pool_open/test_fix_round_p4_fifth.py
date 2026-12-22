"""Sixth fix round (P4-03b): a profile's own seed never decides its own strict heal.

As in test_fix_round_p4.py, every expected outcome is derived from the tagged code named in the
test: where the tagged visit orders disagree, the cross-home change is withheld with one
names-only report (A33); where they agree, the release's result is published. Fixture values are
placeholders; no credential is real.

v2026.9.21 order of one profile visit (P = agent/credential_pool.py, G =
hermes_cli/auth_oauth_grants.py, A = hermes_cli/auth.py, D = agent/credential_persistence.py):
1. strict heal (G:272-294,441-466) against the PERSISTED root OAuth rows only;
2. fallback decision (A:890-894): a surviving local row blocks the fallback, and the visit's
   seeds then go into its own slice (P:898-922);
3. dotenv / singleton upserts (P:2893-2906,2985-3027).
A row of a borrowed source (`env:` ...) is persisted disk-safe (D:99-116): its raw tokens never
reach the root file, so no later heal can match them.
"""

from contextlib import ExitStack
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from test_fix_round_p4 import ANT, env, grant, home, owed, put, row, rows
from test_fix_round_p4_third import ENV_OAUTH
from test_pool_open import execute

from hermes_upgrade.passes import pool_open

IDS = ("root", "profile:alpha", "profile:beta")
LOCAL = "fixture beta local input"


def execute_in_order(root: Path, order: tuple[str, ...]):
    # One tagged visit order, forced: the member census sorted by home ID, no order analysis.
    members = pool_open._members

    def ordered(ctx):
        yield from sorted(members(ctx), key=lambda member: order.index(member.home.id))

    with ExitStack() as stack:
        stack.enter_context(patch.object(pool_open, "_members", ordered))
        stack.enter_context(patch.object(pool_open, "_fork_holds", return_value={}))
        return execute(root, "0.21.3", "0.21.4")


def self_seeded(root: Path, *, beta: str | None = "own", root_env: bool = False) -> dict[str, Path]:
    # Reviewer's `conditional_seed` fixture. Root: one raw `env:` reference. Alpha: a copy of its
    # material under its own ID and a same-ID clone. Beta (optional): an unrelated manual OAuth row
    # whose access token equals a dotenv value: its OWN (`own`), the ROOT's (`root`), or none.
    root.mkdir(parents=True, exist_ok=True)
    if root_env or beta == "root":
        env(root, CLAUDE_CODE_OAUTH_TOKEN=LOCAL)
    put(root, {ANT: [row("reference", priority=3, source=ENV_OAUTH, kind="oauth",
                         refresh_token="fixture reference", last_refresh=10)]})
    alpha = home(root, "alpha")
    put(alpha, {ANT: [grant("copy", "fixture reference", 10),
                      grant("reference", "fixture reference", 10, priority=1)]})
    paths = {"root": root, "alpha": alpha}
    if beta is None:
        return paths
    paths["beta"] = home(root, "beta")
    put(paths["beta"], {ANT: [grant("independent", "fixture independent", 10, access_token=LOCAL)]})
    if beta == "own":
        env(paths["beta"], CLAUDE_CODE_OAUTH_TOKEN=LOCAL)
    return paths


def images(paths: dict[str, Path]) -> dict[str, list]:
    return {name: rows(path, ANT) for name, path in paths.items()}


def tagged_alpha_ids(order: tuple[str, ...]) -> list[str]:
    # Hand-reduced tagged transitions of root and alpha (beta never takes part, see the tests).
    # Alpha's clone `reference` is stripped by ID in every order (G:272-294). Its `copy` is
    # stripped by refresh token only while the root's reference is raw; the root's own load
    # stores it disk-safe (D:99-116), and so does alpha's borrowed save once its slice is empty.
    raw = True
    for name in order:
        if name == "profile:alpha":
            return [] if raw else ["copy"]
        if name == "root":
            raw = False
    raise AssertionError(order)


@pytest.mark.parametrize("beta", ["own", "root"])
def test_dotenv_material_never_lets_beta_borrow_in_the_member_replay(tmp_path, beta):
    # The pass's own member visits in every order: beta's row survives the strict heal (the
    # persisted root never carries the dotenv value raw: before the root's visit it is not
    # there, after it it is stored disk-safe; beta's own seed is computed after its heal), so
    # beta keeps its row and seeds locally (own) or not at all (root). Root and alpha end exactly
    # as in the same order without beta.
    for order in permutations(IDS):
        name = "-".join(item.replace("profile:", "") for item in order)
        paths = self_seeded(tmp_path / beta / name, beta=beta)
        execute_in_order(paths["root"], order)
        reduced = tuple(item for item in order if item != "profile:beta")
        alone = self_seeded(tmp_path / beta / f"{name}-alone", beta=None, root_env=beta == "root")
        execute_in_order(alone["root"], reduced)
        image = images(paths)
        assert {key: image[key] for key in ("root", "alpha")} == images(alone), order
        if beta == "own":
            assert [r["id"] for r in image["alpha"]] == tagged_alpha_ids(order), order
        assert image["beta"][0]["id"] == "independent", order
        local_seeds = [r for r in image["beta"] if r.get("source") == ENV_OAUTH]
        assert len(local_seeds) == (1 if beta == "own" else 0), order


@pytest.mark.parametrize("beta", ["own", "root", "none"])
def test_self_qualifying_seed_does_not_join_the_root_alpha_component(tmp_path, beta):
    # The ordinary pass: root and alpha form one two-home component, determined by PC-2 (a) (the
    # census visits the root first), and alpha's same-ID clone removal is published. Beta never
    # borrows, writes nothing through and reads nothing the root/alpha visits change: it joins no
    # component, so no A33, whichever dotenv holds its row's material.
    alone = self_seeded(tmp_path / "alone", beta=None, root_env=beta == "root")
    result_alone, _ = execute(alone["root"], "0.21.3", "0.21.4")
    paths = self_seeded(tmp_path / "with-beta", beta=beta)
    result, _ = execute(paths["root"], "0.21.3", "0.21.4")
    assert owed(result_alone) == owed(result) == []
    image = images(paths)
    if beta != "root":  # The real clone removal is published.
        assert [r["id"] for r in image["alpha"]] == ["copy"] == tagged_alpha_ids(IDS)
    assert {key: image[key] for key in ("root", "alpha")} == images(alone)
    assert image["beta"][0]["id"] == "independent"


# --- `_borrowers` as a least fixed point ----------------------------------------------------


def candidate(name: str, *grants: dict) -> tuple[SimpleNamespace, dict]:
    return SimpleNamespace(id=f"profile:{name}"), {"credential_pool": {ANT: list(grants)}}


ROOT_DOC = {"credential_pool": {ANT: [grant("stored", "fixture stored", 10)]}}


def borrowers_of(candidates, saves: dict[str, set]) -> tuple[set[str], dict, list[str]]:
    asked = []

    def adds(home_id: str) -> set:
        asked.append(home_id)
        return saves.get(home_id, set())

    lenders, kept = pool_open._borrowers(ANT, candidates, ROOT_DOC, [], adds, False, False)
    return lenders, kept, asked


def test_own_save_material_never_qualifies_its_own_heal():
    # Beta's only possible root material is what its own save would store: it keeps its row.
    candidates = [candidate("beta", grant("independent", "fixture own", 10))]
    lenders, kept, asked = borrowers_of(candidates, {"profile:beta": {("refresh_token", "fixture own")}})
    assert lenders == set()
    assert kept == {"profile:beta": frozenset({0})}
    assert asked == []  # A save is replayed only for a profile already found to borrow.


def test_another_borrowers_save_material_qualifies_a_heal():
    # Positive control: alpha matches the stored root row (ID) and borrows; its save stores
    # material gamma's row matches, so gamma can borrow in an order where alpha visits first.
    # Beta matches only its own save's material and stays kept.
    candidates = [
        candidate("alpha", grant("stored", "fixture other", 10)),
        candidate("beta", grant("beta-row", "fixture beta", 10)),
        candidate("gamma", grant("gamma-row", "fixture saved", 10)),
    ]
    saves = {
        "profile:alpha": {("refresh_token", "fixture saved")},
        "profile:beta": {("refresh_token", "fixture beta")},
        "profile:gamma": {("refresh_token", "fixture gamma never")},
    }
    lenders, kept, asked = borrowers_of(candidates, saves)
    assert lenders == {"profile:alpha", "profile:gamma"}
    assert kept == {"profile:beta": frozenset({0})}
    assert asked == ["profile:alpha", "profile:gamma"]


def test_adoption_material_still_closes_over_profile_rows():
    # Control kept from round 5: alpha's row shares the stored row's ID, so its tokens may be
    # adopted into the root row (G:297-307); delta's row matches those tokens. No save needed.
    candidates = [
        candidate("alpha", grant("stored", "fixture adopted", 20), row("alpha-key", priority=1)),
        candidate("delta", grant("delta-row", "fixture adopted", 20)),
    ]
    lenders, kept, asked = borrowers_of(candidates, {})
    assert lenders == {"profile:delta"}
    assert kept == {"profile:alpha": frozenset({1})}
    assert asked == ["profile:delta"]


def test_root_dotenv_seed_counts_only_as_persisted():
    # The root's own `env:` seed is stored disk-safe (D:99-116): its raw token is no heal material;
    # a seed of an owned source (`hermes_pkce`) is stored raw and is.
    candidates = [candidate("beta", grant("beta-row", "fixture seeded", 10))]
    seed = {"source": ENV_OAUTH, "auth_type": "oauth", "refresh_token": "fixture seeded"}
    for source, borrows in ((ENV_OAUTH, False), ("hermes_pkce", True)):
        lenders, _ = pool_open._borrowers(
            ANT, candidates, ROOT_DOC, [{**seed, "source": source}], lambda _: set(), False, False,
        )
        assert lenders == ({"profile:beta"} if borrows else set()), source
