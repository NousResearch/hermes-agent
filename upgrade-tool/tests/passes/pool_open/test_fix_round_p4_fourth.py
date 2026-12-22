"""Fifth fix round (P4-03a, P4-03b): who writes the root is the tag's own load sequence.

As in test_fix_round_p4.py, every expected outcome is derived from the tagged code named in the
test: where the tagged visit orders disagree, the cross-home change is withheld with one
names-only report (A33); where they agree, the release's result is published. Fixture values are
placeholders; no credential is real.

v2026.9.21 sequence of one profile visit (P = agent/credential_pool.py, G =
hermes_cli/auth_oauth_grants.py, A = hermes_cli/auth.py, D = agent/credential_persistence.py):
1. strict heal (P:2987-2990 calling G:441-466): a profile OAuth row matching a root OAuth row by
   ID, else by refresh/access token (G:272-294), is stripped from the profile;
2. fallback (A:870-894): ONLY when no profile row survives the heal, the root's rows are loaded;
3. scrub test (P:2991-2996) on exactly those loaded rows: a row that is not disk-safe (D:99-116)
   makes the load "changed", whatever the rank does (P:3043-3051);
4. the changed load of a single-use provider is saved BY ID to the root (P:857-922).
"""

from contextlib import ExitStack
from itertools import permutations
from pathlib import Path
from unittest.mock import patch

import pytest
from test_fix_round_p4 import ALPHA_BETA, ANT, fingerprint, grant, home, owed, put, row, rows
from test_fix_round_p4_second import SUPPRESSED
from test_fix_round_p4_third import ENV_OAUTH, borrowed_projection, tagged_alpha_endings, tagged_alpha_kept
from test_pool_open import execute

from hermes_upgrade.passes import pool_open


def execute_in_order(root: Path, source: str, target: str, order: tuple[str, ...]):
    # One tagged visit order, forced: the member census sorted by home ID, no order analysis.
    members = pool_open._members

    def ordered(ctx):
        yield from sorted(members(ctx), key=lambda member: order.index(member.home.id))

    with ExitStack() as stack:
        stack.enter_context(patch.object(pool_open, "_members", ordered))
        stack.enter_context(patch.object(pool_open, "_fork_holds", return_value={}))
        return execute(root, source, target)


# --- P4-03a: a scrub-only save (no seed, no rank change) is a write --------------------------


@pytest.mark.parametrize("order,alpha_kept", [
    (("profile:alpha", "profile:beta", "root"), False),
    (("profile:beta", "profile:alpha", "root"), True),
])
def test_scrub_only_borrowed_save_is_made_in_the_member_visit(tmp_path, order, alpha_kept):
    # Dense priorities (0, 1), no seeds: beta's clone is stripped by ID (step 1), beta loads the
    # root's rows (step 2), the `env:` reference is stored raw, so the load is changed (step 3)
    # and the by-ID save stores the reference disk-safe (step 4). Visiting before alpha, that
    # save removes the material alpha's copy matches: alpha keeps it. Visiting after alpha,
    # alpha's copy was already stripped by the match.
    alpha, beta = borrowed_projection(tmp_path, reference_source=ENV_OAUTH, priorities=(0, 1))
    execute_in_order(tmp_path, "0.21.3", "0.21.4", order)
    assert [r["id"] for r in rows(alpha, ANT)] == (["alpha-reference"] if alpha_kept else [])
    assert rows(beta, ANT) == []
    reference = rows(tmp_path, ANT)[1]
    assert "refresh_token" not in reference
    assert reference["secret_fingerprint"] == fingerprint("fixture reference")


@pytest.mark.parametrize("target", ["0.21.2", "0.21.4"])
def test_dense_scrub_only_save_joins_the_profile_whose_match_it_changes(tmp_path, target):
    # Reviewer's dense_projection witness: the sparse witness of round 4 with priorities already
    # dense, so only the scrub makes beta's borrowed load changed. With the root's position held
    # last the two profile orders disagree (alpha stripped / kept): withheld and named.
    assert tagged_alpha_endings(strips_material=True, beta_borrows=True, root_at=-1) == {False, True}
    source = {"0.21.2": "0.21.1", "0.21.4": "0.21.3"}[target]
    alpha, beta = borrowed_projection(tmp_path, reference_source=ENV_OAUTH, priorities=(0, 1))
    before = [(path / "auth.json").read_bytes() for path in (alpha, beta)]
    result, _ = execute(tmp_path, source, target)
    assert owed(result) == [("pool-open", ALPHA_BETA)]
    assert [(path / "auth.json").read_bytes() for path in (alpha, beta)] == before
    root_rows = rows(tmp_path, ANT)
    assert [(r["id"], r["priority"]) for r in root_rows] == [("independent", 0), ("reference", 1)]
    assert "refresh_token" not in root_rows[1]  # The root's own load: the same in every order.


def test_scrub_only_save_of_a_single_borrower_is_published(tmp_path):
    # PC-2 (a): with one profile the result is determined; the profile visits after the root in
    # the census, which has already stored the reference disk-safe, and the clone is stripped.
    put(tmp_path, {ANT: [grant("independent", "fixture other", 10),
                         row("reference", priority=1, source=ENV_OAUTH, kind="oauth",
                             refresh_token="fixture reference", last_refresh=10)]}, **SUPPRESSED)
    beta = home(tmp_path, "beta")
    put(beta, {ANT: [grant("independent", "fixture other", 10)]}, **SUPPRESSED)
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    assert not result.owed
    assert rows(beta, ANT) == []
    assert "refresh_token" not in rows(tmp_path, ANT)[1]


# --- P4-03b: a profile whose rows survive the strict heal never borrows ----------------------


def unborrowable(root: Path, *, with_beta: bool = True) -> tuple[Path, Path | None]:
    put(root, {ANT: [row("reference", priority=3, source=ENV_OAUTH, kind="oauth",
                         refresh_token="fixture reference", last_refresh=10)]}, **SUPPRESSED)
    alpha = home(root, "alpha")
    put(alpha, {ANT: [grant("copy", "fixture reference", 10)]}, **SUPPRESSED)
    if not with_beta:
        return alpha, None
    beta = home(root, "beta")
    # OAuth, but no root ID or token material in any order, no singleton, no block.
    put(beta, {ANT: [grant("independent", "fixture independent", 10)]}, **SUPPRESSED)
    return alpha, beta


def tagged_unborrowable(order: tuple[str, ...]) -> tuple[bool, bool]:
    # Hand-reduced tagged transitions: (alpha keeps its copy, beta keeps its row).
    # root: its own load stores the `env:` reference disk-safe (D:99-116).
    # alpha: stripped while the reference is raw (G:272-294); empty, it borrows and saves the
    #   reference disk-safe too (P:857-922).
    # beta: its row shares neither ID nor material with any root row in any state (the only
    #   root row is the reference, and only alpha's material can enter it): it survives the
    #   heal, takes no fallback (A:870-894) and saves only its own store.
    raw, alpha_kept = True, True
    for name in order:
        if name == "alpha" and raw:
            alpha_kept = False
        if name == "root" or (name == "alpha" and not alpha_kept):
            raw = False
    return alpha_kept, True


def test_unborrowable_profile_does_not_join_a_two_home_component(tmp_path):
    # Reviewer's `unborrowable` witness: with alpha and root at fixed relative positions every
    # tagged order agrees, beta included, so the result is that of the two-home component,
    # determined by PC-2 (a). No A33, and the stores equal the run without beta.
    for alpha_first in (True, False):
        assert len({
            tagged_unborrowable(order) for order in permutations(("root", "alpha", "beta"))
            if (order.index("alpha") < order.index("root")) == alpha_first
        }) == 1
    alone = tmp_path / "alone"
    alone.mkdir()
    alpha_alone, _ = unborrowable(alone, with_beta=False)
    result_alone, _ = execute(alone, "0.21.3", "0.21.4")
    both = tmp_path / "both"
    both.mkdir()
    alpha, beta = unborrowable(both)
    beta_before = (beta / "auth.json").read_bytes()
    result, _ = execute(both, "0.21.3", "0.21.4")
    assert owed(result_alone) == []
    assert owed(result) == []
    assert rows(alpha, ANT) == rows(alpha_alone, ANT)
    assert rows(both, ANT) == rows(alone, ANT)
    assert (beta / "auth.json").read_bytes() == beta_before


def test_unborrowable_profile_orders_agree_in_the_member_replay(tmp_path):
    # The same fixture through the pass's own member visits: beta keeps its row and never
    # writes the root in any order; alpha's outcome follows its position relative to the root.
    for order in permutations(("root", "profile:alpha", "profile:beta")):
        case = tmp_path / "-".join(name.replace("profile:", "") for name in order)
        case.mkdir()
        alpha, beta = unborrowable(case)
        execute_in_order(case, "0.21.3", "0.21.4", order)
        alpha_kept, beta_kept = tagged_unborrowable(tuple(name.replace("profile:", "") for name in order))
        assert [r["id"] for r in rows(alpha, ANT)] == (["copy"] if alpha_kept else []), order
        assert [r["id"] for r in rows(beta, ANT)] == (["independent"] if beta_kept else []), order


def test_profile_keeping_an_unmatched_oauth_row_never_borrows(tmp_path):
    # P4-03b with a partial match: beta's clone of `independent` is stripped by ID, but its second
    # OAuth row matches no reachable root material, survives the heal and keeps beta off the
    # fallback in every order. Alpha's outcome then depends on its position relative to the
    # root alone (one non-root writer, PC-2 (a)): nothing is withheld, the clone is stripped.
    for alpha_first in (True, False):
        assert len({
            tagged_alpha_kept(order, strips_material=True, beta_borrows=False)
            for order in permutations(("root", "alpha", "beta"))
            if (order.index("alpha") < order.index("root")) == alpha_first
        }) == 1
    alpha, beta = borrowed_projection(tmp_path, reference_source=ENV_OAUTH, priorities=(0, 1))
    put(beta, {ANT: [grant("independent", "fixture other", 10), grant("own", "fixture own", 10, priority=1)]},
        **SUPPRESSED)
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    assert not result.owed
    assert [r["id"] for r in rows(alpha, ANT)] == ["alpha-reference"]  # The root visits first.
    assert [r["id"] for r in rows(beta, ANT)] == ["own"]


def test_profile_matching_only_adopted_material_still_borrows(tmp_path):
    # Control for P4-03b: beta's row matches no STORED root row, but alpha (which keeps an owned
    # API-key row, so it never borrows) adopts fresher material into the root's `ref` (same ID,
    # G:297-307) that beta's row shares. Where alpha visits first, beta is stripped, borrows
    # and its changed load stores the raw `env:` row `other` disk-safe (D:99-116) before
    # gamma's copy of it can match. Gamma also keeps an owned row and never borrows. So with
    # the root last, alpha->beta->gamma keeps gamma's copy and alpha->gamma->beta strips it:
    # beta is a borrower although none of its rows matches the stored image.
    def gamma_kept(order: tuple[str, ...]) -> bool:
        adopted, other_raw, beta_rows, kept = False, True, True, True
        for name in order:
            if name == "alpha":
                adopted = True
            elif name == "beta" and adopted and beta_rows:
                beta_rows, other_raw = False, False
            elif name == "gamma" and other_raw:
                kept = False
        return kept

    assert gamma_kept(("alpha", "beta", "gamma")) is True
    assert gamma_kept(("alpha", "gamma", "beta")) is False
    def build(root: Path) -> tuple[Path, Path, Path]:
        root.mkdir()
        put(root, {ANT: [row("ref", source=ENV_OAUTH, kind="oauth", last_refresh=10,
                             secret_fingerprint=fingerprint("fixture prior")),
                         row("other", priority=1, source=ENV_OAUTH, kind="oauth",
                             refresh_token="fixture other", last_refresh=10)]}, **SUPPRESSED)
        alpha, beta, gamma = (home(root, name) for name in ("alpha", "beta", "gamma"))
        put(alpha, {ANT: [grant("ref", "fixture new", 20), row("alpha-key", priority=1)]}, **SUPPRESSED)
        put(beta, {ANT: [grant("copy", "fixture new", 20)]}, **SUPPRESSED)
        put(gamma, {ANT: [grant("other-copy", "fixture other", 10), row("gamma-key", priority=1)]},
            **SUPPRESSED)
        return alpha, beta, gamma

    for order, kept in ((("profile:alpha", "profile:beta", "profile:gamma", "root"), True),
                        (("profile:alpha", "profile:gamma", "profile:beta", "root"), False)):
        _, _, gamma = build(tmp_path / ("abg" if kept else "agb"))
        execute_in_order(gamma.parent.parent, "0.21.3", "0.21.4", order)
        assert [r["id"] for r in rows(gamma, ANT)] == (["other-copy", "gamma-key"] if kept else ["gamma-key"])
    main = tmp_path / "main"
    alpha, beta, gamma = build(main)
    before = [(path / "auth.json").read_bytes() for path in (alpha, beta, gamma)]
    result, _ = execute(main, "0.21.3", "0.21.4")
    names = "(root, profile:alpha, profile:beta, profile:gamma)."
    assert owed(result) == [("pool-open", f"auth.json#anthropic: Withheld cross-home grant changes {names}")]
    assert [(path / "auth.json").read_bytes() for path in (alpha, beta, gamma)] == before
