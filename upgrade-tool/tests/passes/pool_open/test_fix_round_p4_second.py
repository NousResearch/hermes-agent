"""Second fix round (P4-01, P4-03, P4-04): release outcomes the second review reproduced.

As in test_fix_round_p4.py, every expected outcome is derived from the tagged code named in the
test: where the tagged visit orders disagree, the cross-home change is withheld with one
names-only report (A33); where they agree, the release's result is published. Fixture values are
placeholders; no credential is real.
"""

from itertools import permutations
from pathlib import Path

import pytest
from test_fix_round_p4 import (
    ALPHA_BETA,
    ANT,
    UNREADABLE,
    XAI,
    env,
    fingerprint,
    grant,
    home,
    owed,
    put,
    row,
    rows,
)
from test_pool_open import execute

KEY = "env:ANTHROPIC_API_KEY"

# --- P4-01: a root row the root's own visit introduces is a write-through target ------------


def tagged_endings(root_value: str, values: dict[str, str]) -> set[str]:
    # v2026.9.21 P:2391-2447: the root's visit upserts its dotenv key as a NEW `env:` row.
    # A:870-894 + P:858-929,3045-3057: a profile with no rows loads the root's rows, upserts its
    # own key into that row and writes it back BY ID (update-only): a profile visiting before
    # the root finds no such row and its new row is not written through (lost). So the row
    # ends with the value of the last visit at or after the root's.
    endings = set()
    for order in permutations(["root", *values]):
        value = None
        for name in order:
            if name == "root" or value is not None:
                value = root_value if name == "root" else values[name]
        endings.add(fingerprint(value))
    return endings


def root_seed_borrowers(root: Path, root_value: str, values: dict[str, str]) -> list[Path]:
    put(root, {ANT: [row("root-manual")]})
    env(root, ANTHROPIC_API_KEY=root_value)
    profiles = []
    for name, value in values.items():
        path = home(root, name)
        put(path)
        env(path, ANTHROPIC_API_KEY=value)
        profiles.append(path)
    return profiles


@pytest.mark.parametrize("values", [("fixture alpha", "fixture beta"), ("fixture beta", "fixture alpha")])
@pytest.mark.parametrize("source,target", [("0.21.0", "0.21.1"), ("0.21.3", "0.21.4"), ("0.21.4", "0.21.5")])
def test_borrowers_of_a_row_the_root_seeds_this_round_are_withheld(tmp_path, values, source, target):
    assignment = dict(zip(("alpha", "beta"), values, strict=True))
    assert len(tagged_endings("fixture root", assignment)) == 3  # Order-dependent.
    profiles = root_seed_borrowers(tmp_path, "fixture root", assignment)
    before = [(path / "auth.json").read_bytes() for path in profiles]
    result, _ = execute(tmp_path, source, target)
    # The root's own seed is determinate (every order performs it); the borrowers' write-through
    # onto it is not, so it is withheld and reported once, root first.
    seeded = [r for r in rows(tmp_path, ANT) if r["source"] == KEY]
    assert [r["secret_fingerprint"] for r in seeded] == [fingerprint("fixture root")]
    assert rows(tmp_path, ANT)[0]["id"] == "root-manual"
    assert [(path / "auth.json").read_bytes() for path in profiles] == before
    assert owed(result) == [("pool-open", ALPHA_BETA)]


def test_borrowers_agreeing_with_the_root_seed_publish_it(tmp_path):
    # Every order ends with the one common value: nothing to withhold.
    assignment = {"alpha": "fixture common", "beta": "fixture common"}
    assert tagged_endings("fixture common", assignment) == {fingerprint("fixture common")}
    profiles = root_seed_borrowers(tmp_path, "fixture common", assignment)
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    assert not result.owed
    seeded = [r for r in rows(tmp_path, ANT) if r["source"] == KEY]
    assert [r["secret_fingerprint"] for r in seeded] == [fingerprint("fixture common")]
    assert all(rows(path, ANT) == [] for path in profiles)  # Write-through: no local copy.


def test_borrowers_agreeing_with_each_other_but_not_the_root_seed_are_withheld(tmp_path):
    assignment = {"alpha": "fixture common", "beta": "fixture common"}
    assert len(tagged_endings("fixture root", assignment)) == 2  # Root last, or not.
    root_seed_borrowers(tmp_path, "fixture root", assignment)
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    seeded = [r for r in rows(tmp_path, ANT) if r["source"] == KEY]
    assert [r["secret_fingerprint"] for r in seeded] == [fingerprint("fixture root")]
    assert owed(result) == [("pool-open", ALPHA_BETA)]


def test_borrower_seeds_without_a_root_row_of_their_source_are_determined(tmp_path):
    # No visit introduces an `env:` row at the root (no root dotenv): every borrower's new row is
    # update-only and not written through, in every order. Nothing is order-dependent.
    # Each borrower's load writes the manual row back in its to_dict() form (the same in every
    # order); its new row is not written through.
    put(tmp_path, {ANT: [row("root-manual")]})
    for name in ("alpha", "beta"):
        path = home(tmp_path, name)
        put(path)
        env(path, ANTHROPIC_API_KEY=f"fixture {name}")
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    assert not result.owed
    kept = [(r["id"], r["source"], r["priority"]) for r in rows(tmp_path, ANT)]
    assert kept == [("root-manual", "manual", 0)]


# --- P4-03: a reference joins other grants only through a real dependency -----------------


SUPPRESSED = {"suppressed_sources": {ANT: [KEY, "env:ANTHROPIC_TOKEN", "env:CLAUDE_CODE_OAUTH_TOKEN",
                                           "hermes_pkce", "claude_code"]}}


def disjoint_with_reference(root: Path, reference: dict) -> tuple[Path, Path, Path]:
    put(root, {ANT: [grant("shared", "fixture original", 10),
                     grant("independent", "fixture original other", 9, priority=1),
                     reference]}, **SUPPRESSED)
    alpha, beta, gamma = (home(root, name) for name in ("alpha", "beta", "gamma"))
    put(alpha, {ANT: [grant("shared", "fixture first", 20)]}, **SUPPRESSED)
    put(beta, {ANT: [grant("shared", "fixture second", 20)]}, **SUPPRESSED)
    put(gamma, {ANT: [grant("independent", "fixture third", 30)]}, **SUPPRESSED)
    return alpha, beta, gamma


@pytest.mark.parametrize("ref_source,kind", [
    (KEY, "api_key"), ("env:CLAUDE_CODE_OAUTH_TOKEN", "api_key"), ("env:CLAUDE_CODE_OAUTH_TOKEN", "oauth"),
])
@pytest.mark.parametrize("target", ["0.21.2", "0.21.4"])
def test_inert_seeded_reference_does_not_withhold_an_independent_grant(tmp_path, target, ref_source, kind):
    # v2026.9.21 G:272-294,441-466: gamma's copy of `independent` is its only copy, so every
    # order adopts its fresher material (30) and strips the copy. An API-key reference takes
    # part in no grant join (the heal indexes OAuth rows only, G:186-221). An OAuth reference
    # is a heal candidate, but strict matching needs its ID or its token material (G:272-294),
    # and it shares neither with any profile row. With its seeds suppressed and no dotenv value
    # no visit writes it, load_pool keeps an `env:` reference (P:2910-2934), and the rank
    # (P:2454-2475) keeps the dense priorities. Only the order-dependent `shared` copies are
    # withheld (P4-03 ruling: join on a real dependency, never on the row kind alone).
    source = {"0.21.2": "0.21.1", "0.21.4": "0.21.3"}[target]
    reference = row("ref", priority=2, source=ref_source, kind=kind,
                    secret_fingerprint=fingerprint("fixture prior"))
    alpha, beta, gamma = disjoint_with_reference(tmp_path, reference)
    before = [(path / "auth.json").read_bytes() for path in (alpha, beta)]
    result, _ = execute(tmp_path, source, target)
    root_rows = rows(tmp_path, ANT)
    assert [r.get("last_refresh") for r in root_rows] == [10, 30, None]
    assert root_rows[1]["refresh_token"] == "fixture third"
    assert root_rows[2] == reference
    assert rows(gamma, ANT) == []
    assert [(path / "auth.json").read_bytes() for path in (alpha, beta)] == before
    assert owed(result) == [("pool-open", ALPHA_BETA)]


def test_written_reference_still_joins_its_writers(tmp_path):
    # Control: the same reference with two disagreeing rowless borrowers (P4-01 writers). The
    # writers join the reference, not the unrelated grants: gamma's grant still proceeds.
    reference = row("ref", priority=1, source=KEY, secret_fingerprint=fingerprint("fixture prior"))
    put(tmp_path, {ANT: [grant("independent", "fixture original other", 9), reference]})
    gamma = home(tmp_path, "gamma")
    put(gamma, {ANT: [grant("independent", "fixture third", 30)]})
    for name in ("alpha", "beta"):
        path = home(tmp_path, name)
        put(path)
        env(path, ANTHROPIC_API_KEY=f"fixture {name}")
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    root_rows = rows(tmp_path, ANT)
    assert root_rows[0]["last_refresh"] == 30
    assert root_rows[1]["secret_fingerprint"] == fingerprint("fixture prior")
    assert rows(gamma, ANT) == []
    assert owed(result) == [("pool-open", ALPHA_BETA)]


@pytest.mark.parametrize("ref_source,kept", [
    ("claude_code", True), ("hermes_pkce", False), ("env:CLAUDE_CODE_OAUTH_TOKEN", True),
])
def test_seeded_oauth_reference_without_a_dependency_is_its_own_component(tmp_path, ref_source, kept):
    # A suppressed, non-manual OAuth row that no profile row matches by ID or token material
    # (G:272-294) and that no writer or root seed reaches: whatever the root's own load does
    # with it (P:2910-2934: an `env:` row is kept; a `hermes_pkce` row with no singleton seeding
    # it is pruned; a `claude_code` row depends on a login file outside the installation and is
    # kept as found; a kept borrowed row is written disk-safe, its secret as a fingerprint,
    # P:2993-2996), it does so once in every order and no other home's grant depends on it.
    # Grouping is by dependency only: `shared` (alpha, beta) is withheld, gamma's `independent`
    # proceeds and gamma is not named. A bare `hermes_pkce` row reaches the root singleton only
    # when root has one (G:453), which is not the case here.
    reference = row("ref", priority=2, source=ref_source, kind="oauth", refresh_token="fixture prior")
    alpha, beta, gamma = disjoint_with_reference(tmp_path, reference)
    before = [(path / "auth.json").read_bytes() for path in (alpha, beta)]
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    assert owed(result) == [("pool-open", ALPHA_BETA)]
    root_rows = rows(tmp_path, ANT)
    assert [r.get("last_refresh") for r in root_rows[:2]] == [10, 30]
    assert root_rows[1]["refresh_token"] == "fixture third"
    assert [disk_safe(r) for r in root_rows[2:]] == ([disk_safe(reference)] if kept else [])
    assert rows(gamma, ANT) == []
    assert [(path / "auth.json").read_bytes() for path in (alpha, beta)] == before


def disk_safe(stored_row: dict) -> tuple:
    # The root's own load (P:2993-2996) keeps a borrowed row's identity and replaces its secret
    # with a fingerprint (agent/credential_persistence.py); compare that projection.
    secret = stored_row.get("refresh_token")
    return (stored_row["id"], stored_row["source"], stored_row["auth_type"], stored_row["priority"],
            stored_row.get("secret_fingerprint") or (fingerprint(secret) if secret else None))


def reference_forks(root: Path, reference: dict, copies: list[dict]) -> Path:
    put(root, {ANT: [grant("independent", "fixture original other", 9), reference]}, **SUPPRESSED)
    for name, copy in zip(("alpha", "beta"), copies, strict=True):
        put(home(root, name), {ANT: [copy]}, **SUPPRESSED)
    gamma = home(root, "gamma")
    put(gamma, {ANT: [grant("independent", "fixture third", 30)]}, **SUPPRESSED)
    return gamma


def tagged_reference_endings(copies: list[tuple[str, int]]) -> set[str]:
    # G:272-307: each copy matching the reference is stripped; its material is adopted only
    # when strictly fresher than the root row's at that moment (the reference scores 10).
    endings = set()
    for order in permutations(copies):
        value, score = "prior", 10
        for material, stamp in order:
            if stamp > score:
                value, score = material, stamp
        endings.add(value)
    return endings


def tagged_material_copies_kept(order: tuple[str, ...]) -> tuple[bool, bool]:
    # The `material` case below with the root visiting last (G:272-294, P:857-895, D:99-116):
    # a copy sharing the reference's refresh material is stripped while the reference still
    # stores it raw; a profile left empty (alpha or beta stripped, gamma after its `independent`
    # copy is stripped by ID) borrows the root's rows and its save stores the `claude_code`
    # reference disk-safe, removing that material before any later copy can match it.
    material, kept = True, {"alpha": True, "beta": True}
    for name in order:
        if name in kept and material:
            kept[name] = False
        material = material and name in kept and kept[name]
    return kept["alpha"], kept["beta"]


@pytest.mark.parametrize("by", ["id", "material"])
def test_seeded_oauth_reference_joins_the_profile_rows_that_match_it(tmp_path, by):
    # Control: the same kind of suppressed seeded OAuth reference, now matched by alpha's and
    # beta's copies through a real dependency, a copied row ID or shared refresh-token material
    # (G:272-294). Equal-score copies disagree on the material the root keeps, so that
    # component is withheld and names root, alpha and beta. By ID, gamma's independent grant
    # depends on neither and proceeds: its borrowed-root save strips the reference's raw
    # material, which an ID match does not read. By material, that same save removes what the
    # copies match (P4-03, fourth round): gamma's position decides whether they are stripped,
    # so gamma joins the withheld component and is named too.
    assert tagged_reference_endings([("alpha", 20), ("beta", 20)]) == {"alpha", "beta"}
    gamma_orders = {
        order: tagged_material_copies_kept(order) for order in permutations(("alpha", "beta", "gamma"))
    }
    assert gamma_orders["gamma", "alpha", "beta"] != gamma_orders["alpha", "gamma", "beta"]
    reference = row("ref", priority=1, source="claude_code", kind="oauth", refresh_token="fixture prior",
                    last_refresh=10)
    if by == "id":
        copies = [grant("ref", f"fixture {name}", 20) for name in ("alpha", "beta")]
    else:
        copies = [grant(f"copy-{name}", "fixture prior", 20, access_token=f"fixture access {name}")
                  for name in ("alpha", "beta")]
    gamma = reference_forks(tmp_path, reference, copies)
    profiles = [tmp_path / "profiles" / name for name in ("alpha", "beta")]
    if by == "material":
        profiles.append(gamma)
    before = [(path / "auth.json").read_bytes() for path in profiles]
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    root_rows = rows(tmp_path, ANT)
    assert disk_safe(root_rows[1]) == disk_safe(reference)  # Only the root's own load wrote it.
    assert [(path / "auth.json").read_bytes() for path in profiles] == before
    if by == "material":
        assert owed(result) == [("pool-open", ALPHA_BETA.replace(").", ", profile:gamma)."))]
        assert root_rows[0]["last_refresh"] == 9 and root_rows[0]["refresh_token"] == "fixture original other"
        return
    assert owed(result) == [("pool-open", ALPHA_BETA)]
    assert root_rows[0]["last_refresh"] == 30 and root_rows[0]["refresh_token"] == "fixture third"
    assert rows(gamma, ANT) == []


def test_root_seed_acts_on_every_stored_row_of_its_source(tmp_path):
    # P:2393-2399: the root's own seed of `env:ANTHROPIC_API_KEY` updates the first stored row
    # of that source and removes the later duplicate `x`, an OAuth row alpha's and beta's
    # copies match by ID (G:272-294). Root first: `x` is gone and both copies are kept; root
    # last: a copy's material is adopted into `x`, both copies are stripped, then `x` is
    # removed. The orders disagree, so the copies are withheld; the root's own seed proceeds.
    put(tmp_path, {ANT: [row("k", source=KEY, secret_fingerprint=fingerprint("fixture key")),
                         row("x", priority=1, source=KEY, kind="oauth", refresh_token="fixture x",
                             last_refresh=10)]})
    env(tmp_path, ANTHROPIC_API_KEY="fixture key")
    profiles = []
    for name in ("alpha", "beta"):
        path = home(tmp_path, name)
        put(path, {ANT: [grant("x", "fixture copy", 20)]})
        profiles.append(path)
    before = [(path / "auth.json").read_bytes() for path in profiles]
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    assert owed(result) == [("pool-open", ALPHA_BETA)]
    assert [(r["id"], r["source"]) for r in rows(tmp_path, ANT)] == [("k", KEY)]
    assert [(path / "auth.json").read_bytes() for path in profiles] == before


# --- P4-04: one receipt per physical store, whichever opener stops on it --------------------


@pytest.mark.parametrize("source,target", [("0.21.0", "0.21.1"), ("0.21.3", "0.21.4"), ("0.20.0", "0.20.1")])
def test_unreadable_root_envelope_with_admitted_dependents_is_reported_once(tmp_path, source, target):
    # The root's own open and each dependent's fork projection stop on the same unreadable
    # root/auth.json: one A03 receipt for that store, the bytes left as they are.
    (tmp_path / "auth.json").write_text("{", encoding="utf-8")
    for name in ("alpha", "beta"):
        path = home(tmp_path, name)
        put(path)
        env(path, ANTHROPIC_API_KEY="fixture api")
    result, _ = execute(tmp_path, source, target)
    assert (tmp_path / "auth.json").read_text(encoding="utf-8") == "{"
    assert [(kind, message) for kind, message in owed(result) if kind == "damaged"] == [
        ("damaged", f"A03: root/auth.json: {UNREADABLE}"),
    ]


@pytest.mark.parametrize("provider,key", [(ANT, "ANTHROPIC_API_KEY"), (XAI, "XAI_API_KEY")])
def test_malformed_root_row_with_admitted_dependents_is_reported_once(tmp_path, provider, key):
    put(tmp_path, {provider: [42]})
    before = (tmp_path / "auth.json").read_bytes()
    for name in ("alpha", "beta"):
        path = home(tmp_path, name)
        put(path)
        env(path, **{key: "fixture api"})
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    assert (tmp_path / "auth.json").read_bytes() == before
    assert owed(result) == [("damaged", f"A03: root/auth.json: {UNREADABLE}")]


# --- P4-01 (rank): a borrower's in-memory seed row re-ranks a borrowed seeded row ----------


RANK = ["env:ANTHROPIC_TOKEN", "env:CLAUDE_CODE_OAUTH_TOKEN", "hermes_pkce", "claude_code", KEY]


def tagged_rank_endings(root_rows: list[dict], root_env: set[str], borrowers: list[set[str]]) -> set[tuple]:
    # v2026.9.21 P:2393-2405 (a new source is appended at max priority + 1), P:2454-2475 (rank:
    # manual rows by priority, then seeded rows by source rank, priority, label), P:857-893 (a
    # borrower writes changed rows back to the root BY ID; its new rows are dropped). Fixture
    # values agree, so only priorities can differ between visit orders.
    def visit(stored: list[dict], sources: set[str], borrower: bool) -> list[dict]:
        entries = [dict(r) for r in stored]
        for source in sorted(sources):
            if not any(r["source"] == source for r in entries):
                top = max((r["priority"] for r in entries), default=-1) + 1
                entries.append({"id": f"new-{source}", "source": source, "priority": top, "label": source})
        manual_rows = sorted((r for r in entries if r["source"] == "manual"), key=lambda r: r["priority"])
        seeded = sorted((r for r in entries if r["source"] != "manual"),
                        key=lambda r: (RANK.index(r["source"]), r["priority"], r["label"]))
        for priority, r in enumerate([*manual_rows, *seeded]):
            r["priority"] = priority
        if not borrower:
            return entries
        by_id = {r["id"]: r for r in entries}
        return [by_id[r["id"]] for r in stored]

    endings = set()
    homes = ["root", *range(len(borrowers))]
    for order in permutations(homes):
        stored = [dict(r) for r in root_rows]
        for name in order:
            stored = visit(stored, root_env if name == "root" else borrowers[name], name != "root")
        endings.add(tuple(sorted((r["source"], r["priority"]) for r in stored)))
    return endings


def rank_fixture(root: Path, root_env: dict[str, str], borrower_env: dict[str, str]) -> list[Path]:
    reference = row("ref", priority=1, source=KEY, secret_fingerprint=fingerprint("fixture key"), label=KEY)
    put(root, {ANT: [row("m"), reference]})
    env(root, **root_env)
    profiles = []
    for name in ("alpha", "beta"):
        path = home(root, name)
        put(path)
        env(path, **borrower_env)
        profiles.append(path)
    return profiles


@pytest.mark.parametrize("target", ["0.21.1", "0.21.2", "0.21.4", "0.21.5"])
def test_borrower_seed_ranked_first_withholds_the_rank_write_through(tmp_path, target):
    # alpha/beta seed env:ANTHROPIC_TOKEN (rank 0) in memory: the borrowed env:ANTHROPIC_API_KEY
    # row (rank 4) moves to priority 2 and is written through; the root's load moves it back.
    stored = [{"id": "m", "source": "manual", "priority": 0, "label": "manual"},
              {"id": "ref", "source": KEY, "priority": 1, "label": KEY}]
    token = "env:ANTHROPIC_TOKEN"
    assert tagged_rank_endings(stored, set(), [{token}, {token}]) == {
        ((KEY, 1), ("manual", 0)), ((KEY, 2), ("manual", 0)),
    }
    source = {"0.21.1": "0.21.0", "0.21.2": "0.21.1", "0.21.4": "0.21.3", "0.21.5": "0.21.4"}[target]
    profiles = rank_fixture(tmp_path, {}, {"ANTHROPIC_TOKEN": "fixture token"})
    result, _ = execute(tmp_path, source, target)
    assert [(r["id"], r["priority"]) for r in rows(tmp_path, ANT)] == [("m", 0), ("ref", 1)]
    assert all(rows(path, ANT) == [] for path in profiles)
    assert owed(result) == [("pool-open", ALPHA_BETA)]


def test_borrower_seed_ranked_after_the_borrowed_row_is_determined(tmp_path):
    # Control: the borrowed row is env:ANTHROPIC_TOKEN (rank 0); the borrowers' in-memory
    # env:ANTHROPIC_API_KEY row (rank 4) sorts after it. Every order keeps the priorities.
    token = "env:ANTHROPIC_TOKEN"
    stored = [{"id": "m", "source": "manual", "priority": 0, "label": "manual"},
              {"id": "ref", "source": token, "priority": 1, "label": token}]
    assert len(tagged_rank_endings(stored, set(), [{KEY}, {KEY}])) == 1
    reference = row("ref", priority=1, source="env:ANTHROPIC_TOKEN", label="env:ANTHROPIC_TOKEN",
                    secret_fingerprint=fingerprint("fixture token"))
    put(tmp_path, {ANT: [row("m"), reference]})
    for name in ("alpha", "beta"):
        path = home(tmp_path, name)
        put(path)
        env(path, ANTHROPIC_API_KEY="fixture key")
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    assert not result.owed
    assert [(r["id"], r["priority"]) for r in rows(tmp_path, ANT)] == [("m", 0), ("ref", 1)]


def test_root_seeding_the_same_source_makes_the_rank_determined(tmp_path):
    # Control: the root seeds the same env:ANTHROPIC_TOKEN value itself, so every view ranks the
    # borrowed row after that row: priority 2 in every order, and nothing is withheld.
    stored = [{"id": "m", "source": "manual", "priority": 0, "label": "manual"},
              {"id": "ref", "source": KEY, "priority": 1, "label": KEY}]
    token = "env:ANTHROPIC_TOKEN"
    assert len(tagged_rank_endings(stored, {token}, [{token}, {token}])) == 1
    rank_fixture(tmp_path, {"ANTHROPIC_TOKEN": "fixture token"}, {"ANTHROPIC_TOKEN": "fixture token"})
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    assert not result.owed
    ranked = sorted((r["source"], r["priority"]) for r in rows(tmp_path, ANT))
    assert ranked == [(KEY, 2), (token, 1), ("manual", 0)]
