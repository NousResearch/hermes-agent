"""Fourth fix round (P4-03): a seedless borrowed-root save is a cross-home write.

As in test_fix_round_p4.py, every expected outcome is derived from the tagged code named in the
test: where the tagged visit orders disagree, the cross-home change is withheld with one
names-only report (A33); where they agree, the release's result is published. Fixture values are
placeholders; no credential is real.

v2026.9.21 tagged path of one profile visit (P = agent/credential_pool.py, G =
hermes_cli/auth_oauth_grants.py, D = agent/credential_persistence.py):
- P:2985-2990 the strict heal runs first (G:441-466): a profile OAuth row that matches a root
  OAuth row by copied ID or shared token material (G:272-294) is stripped from the profile;
- a profile whose slice is then empty loads the root's rows (A:870-894) and, for a single-use
  provider, saves its changed rows back to the root BY ID (P:857-895, 3018-3051);
- the load is "changed" when a stored row is not disk-safe (D:99-116: a borrowed source keeps
  only a fingerprint of its secret) or the Anthropic rank renumbers a priority (P:2454-2475);
  the save then writes every borrowed row's disk-safe projection.
So a seedless borrower can remove the token material another profile's strict match reads.
"""

from itertools import permutations
from pathlib import Path

import pytest
from test_fix_round_p4 import ALPHA_BETA, ANT, fingerprint, grant, home, owed, put, row, rows
from test_fix_round_p4_second import SUPPRESSED, disjoint_with_reference, disk_safe
from test_pool_open import execute

ENV_OAUTH = "env:CLAUDE_CODE_OAUTH_TOKEN"


def borrowed_projection(root: Path, *, reference_source: str, priorities: tuple[int, int],
                        beta_owns_pool: bool = False) -> tuple[Path, Path]:
    # Root: an independent grant and a reference row; alpha holds a copy of the reference's
    # refresh material under its own ID; beta holds a clone of the independent grant (same ID,
    # same freshness: stripped without adoption, G:297-307). No seeds anywhere.
    independent, reference_priority = priorities
    put(root, {ANT: [grant("independent", "fixture other", 10, priority=independent),
                     row("reference", priority=reference_priority, source=reference_source, kind="oauth",
                         refresh_token="fixture reference", last_refresh=10)]}, **SUPPRESSED)
    alpha, beta = home(root, "alpha"), home(root, "beta")
    put(alpha, {ANT: [grant("alpha-reference", "fixture reference", 10)]}, **SUPPRESSED)
    beta_rows = [grant("independent", "fixture other", 10)]
    if beta_owns_pool:
        beta_rows.append(row("unrelated-key"))  # An owned API-key row: beta never borrows.
    put(beta, {ANT: beta_rows}, **SUPPRESSED)
    return alpha, beta


def tagged_alpha_kept(order: tuple[str, ...], *, strips_material: bool, beta_borrows: bool) -> bool:
    # Hand-reduced tagged transitions of the fixture above: whether alpha keeps its row.
    # root: its own load writes the reference disk-safe (D:99-116) when its source is borrowed.
    # alpha: stripped while the reference still carries the shared material (G:272-294); then
    #   empty, it borrows and its save writes the reference disk-safe too.
    # beta: its clone is stripped by ID; when that empties it, it borrows and saves likewise.
    material, kept = True, True
    for name in order:
        if name == "alpha" and material:
            kept = False
        if strips_material and (name == "root" or (name == "alpha" and not kept)
                                or (name == "beta" and beta_borrows)):
            material = False
    return kept


def tagged_alpha_endings(*, root_at: int | None = None, **model: bool) -> set[bool]:
    return {
        tagged_alpha_kept(order, **model)
        for order in permutations(("root", "alpha", "beta"))
        if root_at is None or order[root_at] == "root"  # The root's position held fixed.
    }


@pytest.mark.parametrize("target", ["0.21.2", "0.21.4"])
def test_seedless_borrowed_root_save_joins_the_profile_whose_match_it_changes(tmp_path, target):
    # Reviewer's witness (P4-03): with the root's position held fixed (last), the two profile
    # orders disagree: alpha->beta strips alpha's copy, beta->alpha keeps it, because beta's
    # seedless borrowed-root save (sparse priorities 3 and 7 renumbered, and an `env:` row
    # stored with raw refresh material) removes the material before alpha matches.
    assert tagged_alpha_endings(strips_material=True, beta_borrows=True, root_at=-1) == {False, True}
    source = {"0.21.2": "0.21.1", "0.21.4": "0.21.3"}[target]
    alpha, beta = borrowed_projection(tmp_path, reference_source=ENV_OAUTH, priorities=(3, 7))
    before = [(path / "auth.json").read_bytes() for path in (alpha, beta)]
    result, _ = execute(tmp_path, source, target)
    # Withheld and named: alpha's and beta's stores are left as they are. The root's own load is
    # the same in every order and proceeds: the reference is stored disk-safe, ranks renumbered.
    assert owed(result) == [("pool-open", ALPHA_BETA)]
    assert [(path / "auth.json").read_bytes() for path in (alpha, beta)] == before
    root_rows = rows(tmp_path, ANT)
    assert [(r["id"], r["priority"]) for r in root_rows] == [("independent", 0), ("reference", 1)]
    assert "refresh_token" not in root_rows[1]
    assert root_rows[1]["secret_fingerprint"] == fingerprint("fixture reference")


@pytest.mark.parametrize("beta_owns_pool", [False, True])
def test_borrowed_root_save_without_a_material_change_is_determined(tmp_path, beta_owns_pool):
    # No-dependency control: the reference is a manual row (owned: D:99-116 keeps its material)
    # and the root priorities are already dense, so no borrowed-root save changes any material a
    # strict match reads (G:272-294) and every order strips both copies.
    assert tagged_alpha_endings(strips_material=False, beta_borrows=True) == {False}
    alpha, beta = borrowed_projection(tmp_path, reference_source="manual", priorities=(0, 1),
                                      beta_owns_pool=beta_owns_pool)
    root_before = (tmp_path / "auth.json").read_bytes()
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    assert not result.owed
    assert rows(alpha, ANT) == []
    assert [r["id"] for r in rows(beta, ANT)] == (["unrelated-key"] if beta_owns_pool else [])
    assert (tmp_path / "auth.json").read_bytes() == root_before


def test_material_change_without_a_second_borrower_is_determined(tmp_path):
    # Control: the reviewer's variant where beta keeps an owned API-key row and never borrows.
    # Only alpha's own visit and the root's touch the reference: alpha's outcome depends on its
    # position relative to the root alone, never on beta's (one non-root member, PC-2 (a));
    # beta's clone depends on an ID match only, which no save changes (a renumbered priority is
    # not read by G:272-294). Nothing is withheld.
    for alpha_first in (True, False):
        assert len({
            tagged_alpha_kept(order, strips_material=True, beta_borrows=False)
            for order in permutations(("root", "alpha", "beta"))
            if (order.index("alpha") < order.index("root")) == alpha_first
        }) == 1
    _, beta = borrowed_projection(tmp_path, reference_source=ENV_OAUTH, priorities=(3, 7),
                                  beta_owns_pool=True)
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    assert not result.owed
    assert [r["id"] for r in rows(beta, ANT)] == ["unrelated-key"]
    root_rows = rows(tmp_path, ANT)
    assert [(r["id"], r["priority"]) for r in root_rows] == [("independent", 0), ("reference", 1)]
    assert "refresh_token" not in root_rows[1]


def test_rowless_borrower_save_joins_the_profile_whose_match_it_changes(tmp_path):
    # A profile with no rows at all borrows from its first visit: its seedless save writes the
    # reference disk-safe (P:857-895, D:99-116). Alpha matches the reference by material and
    # beta (rowless) can remove it first: order-dependent, withheld and named.
    put(tmp_path, {ANT: [row("reference", priority=0, source=ENV_OAUTH, kind="oauth",
                             refresh_token="fixture reference", last_refresh=10),
                         grant("other", "fixture other", 10, priority=1)]}, **SUPPRESSED)
    alpha, beta = home(tmp_path, "alpha"), home(tmp_path, "beta")
    put(alpha, {ANT: [grant("alpha-reference", "fixture reference", 10)]}, **SUPPRESSED)
    put(beta, {}, **SUPPRESSED)
    before = [(path / "auth.json").read_bytes() for path in (alpha, beta)]
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    assert owed(result) == [("pool-open", ALPHA_BETA)]
    assert [(path / "auth.json").read_bytes() for path in (alpha, beta)] == before
    reference = next(r for r in rows(tmp_path, ANT) if r["id"] == "reference")
    assert "refresh_token" not in reference  # The root's own load: the same in every order.


@pytest.mark.parametrize("ref_source,kind", [
    ("env:ANTHROPIC_API_KEY", "api_key"), (ENV_OAUTH, "api_key"), (ENV_OAUTH, "oauth"),
])
def test_stored_raw_reference_nobody_matches_does_not_join_the_borrowers(tmp_path, ref_source, kind):
    # Control for the inert reference: every borrower's save writes the reference disk-safe, but
    # no profile row shares its ID or material (G:272-294), so no profile reads what they write;
    # only `shared` (alpha, beta) is withheld and gamma's independent grant proceeds.
    reference = row("ref", priority=2, source=ref_source, kind=kind, refresh_token="fixture prior")
    alpha, beta, gamma = disjoint_with_reference(tmp_path, reference)
    before = [(path / "auth.json").read_bytes() for path in (alpha, beta)]
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    assert owed(result) == [("pool-open", ALPHA_BETA)]
    root_rows = rows(tmp_path, ANT)
    assert [r.get("last_refresh") for r in root_rows[:2]] == [10, 30]
    assert "refresh_token" not in root_rows[2]
    assert disk_safe(root_rows[2]) == disk_safe(reference)
    assert rows(gamma, ANT) == []
    assert [(path / "auth.json").read_bytes() for path in (alpha, beta)] == before


def test_adoption_then_borrowed_save_joins_the_borrower(tmp_path):
    # State-dependent write path: the root's `env:` reference is already disk-safe (nothing for a
    # save to strip on the stored image). Alpha keeps an owned API-key row, so it never borrows;
    # its fresher copy of `ref` (same ID) is adopted into the reference (G:297-307), raw. Beta's
    # row shares that adopted refresh material and matches it while it is raw (G:272-294).
    # Gamma has no rows: its seedless borrowed-root save stores the reference disk-safe again
    # (D:99-116). With the root last, alpha->beta->gamma strips beta's row and
    # alpha->gamma->beta keeps it: gamma's position decides, so gamma is named with them.
    def beta_kept(order: tuple[str, ...]) -> bool:
        raw, kept = False, True
        for name in order:
            raw = name == "alpha" or (raw and name != "gamma")
            if name == "beta" and raw:
                kept = False
        return kept

    endings = {beta_kept((*order, "root")) for order in permutations(("alpha", "beta", "gamma"))}
    assert beta_kept(("alpha", "beta", "gamma")) is False and beta_kept(("alpha", "gamma", "beta")) is True
    assert endings == {False, True}
    put(tmp_path, {ANT: [row("ref", source=ENV_OAUTH, kind="oauth", last_refresh=10,
                             secret_fingerprint=fingerprint("fixture prior"))]}, **SUPPRESSED)
    alpha, beta, gamma = (home(tmp_path, name) for name in ("alpha", "beta", "gamma"))
    put(alpha, {ANT: [grant("ref", "fixture new", 20), row("alpha-key", priority=1)]}, **SUPPRESSED)
    put(beta, {ANT: [grant("copy", "fixture new", 20)]}, **SUPPRESSED)
    put(gamma, {}, **SUPPRESSED)
    before = [(path / "auth.json").read_bytes() for path in (alpha, beta, gamma)]
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    names = "(root, profile:alpha, profile:beta, profile:gamma)."
    assert owed(result) == [("pool-open", f"auth.json#anthropic: Withheld cross-home grant changes {names}")]
    assert [(path / "auth.json").read_bytes() for path in (alpha, beta, gamma)] == before
