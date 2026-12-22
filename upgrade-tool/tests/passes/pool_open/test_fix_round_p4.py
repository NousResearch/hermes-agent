"""Fix round P4-01..P4-08: release outcomes the review reproduced, as behaviour contracts.

Every expected outcome below is derived from the tagged code named in the test, not from the
pass: profile visit order is not stored (PC-2), so where the tagged orders disagree the
cross-home change is withheld with one names-only report, and where they agree the release's
result is published. Fixture values are placeholders; no credential is real.
"""

import base64
import hashlib
import json
from dataclasses import replace
from itertools import permutations
from pathlib import Path

import pytest
from test_pool_open import execute

from hermes_upgrade.passes.machine import Machine

ANT = "anthropic"
CODEX = "openai-codex"
XAI = "xai-oauth"
HOLD = "Withheld cross-home grant changes"
ALPHA_BETA = f"auth.json#anthropic: {HOLD} (root, profile:alpha, profile:beta)."
UNREADABLE = "Credential store could not be opened safely; pool changes withheld."


def home(root: Path, name: str = "") -> Path:
    if not name:
        return root
    path = root / "profiles" / name
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.yaml").write_text("{}\n", encoding="utf-8")
    return path


def put(path: Path, pools: dict | None = None, blocks: dict | None = None, **extra) -> None:
    document = {"version": 1, "providers": blocks or {}, "credential_pool": pools or {}, **extra}
    (path / "auth.json").write_text(json.dumps(document), encoding="utf-8")


def stored(path: Path) -> dict:
    return json.loads((path / "auth.json").read_bytes())


def rows(path: Path, provider: str) -> list:
    return stored(path).get("credential_pool", {}).get(provider, [])


def row(ident: str, priority=0, source: str = "manual", kind: str = "api_key", **fields) -> dict:
    return {"id": ident, "source": source, "auth_type": kind, "priority": priority, **fields}


def grant(ident: str, refresh: str, score: int, **fields) -> dict:
    return row(ident, kind="oauth", refresh_token=refresh, last_refresh=score, **fields)


def env(path: Path, **values: str) -> None:
    (path / ".env").write_text("".join(f"{k}={v}\n" for k, v in values.items()), encoding="utf-8")


def owed(result) -> list[tuple[str, str]]:
    return [(item.kind, item.message) for item in result.owed]


def fingerprint(value: str) -> str:
    # v2026.9.21 agent/credential_persistence.py:123-148 (disk-safe reference of a borrowed source).
    return "sha256:" + hashlib.sha256(value.encode()).hexdigest()[:16]


def ids(start: int) -> Machine:
    issued = iter(f"{i:06x}".ljust(32, "0") for i in range(start, start + 1000))
    return replace(Machine.current(), new_uuid_hex=issued.__next__)


# --- P4-01: typed-only (env) borrowers are cross-home writers --------------------------------


def env_borrowers(root: Path, values: tuple[str, str]) -> list[Path]:
    put(root, {ANT: [row("shared", source="env:ANTHROPIC_API_KEY", label="same label",
                         secret_fingerprint=fingerprint("fixture original"))]})
    profiles = [home(root, name) for name in ("alpha", "beta")]
    for path, value in zip(profiles, values, strict=True):
        env(path, ANTHROPIC_API_KEY=value)
        put(path)
    return profiles


def test_disagreeing_env_borrowers_withhold_the_root_update(tmp_path):
    # v2026.9.21 A:870-894: a profile with no rows loads the root's; P:2391-2447 upserts its dotenv
    # key into the existing `env:ANTHROPIC_API_KEY` row; P:858-929,3045-3057 writes the changed row
    # back to the root by ID. The last profile visited decides the fingerprint, and the visit
    # order is not stored: both orders' results differ, so the root row is withheld.
    endings = {fingerprint(order[-1]) for order in permutations(("fixture alpha", "fixture beta"))}
    assert len(endings) == 2
    profiles = env_borrowers(tmp_path, ("fixture alpha", "fixture beta"))
    before = [(path / "auth.json").read_bytes() for path in (tmp_path, *profiles)]
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    assert [(path / "auth.json").read_bytes() for path in (tmp_path, *profiles)] == before
    assert owed(result) == [("pool-open", ALPHA_BETA)]


@pytest.mark.parametrize("target", ["0.21.1", "0.21.4", "0.21.5"])
def test_agreeing_env_borrowers_publish_their_common_value(tmp_path, target):
    # The same upsert in every order: the row ends with that value whatever the order.
    source = {"0.21.1": "0.21.0", "0.21.4": "0.21.3", "0.21.5": "0.21.4"}[target]
    profiles = env_borrowers(tmp_path, ("fixture common", "fixture common"))
    result, _ = execute(tmp_path, source, target)
    assert not result.owed
    (shared,) = rows(tmp_path, ANT)
    assert shared["secret_fingerprint"] == fingerprint("fixture common")
    assert "access_token" not in shared  # The borrowed source stays a disk-safe reference.
    assert all(rows(path, ANT) == [] for path in profiles)  # Write-through: no local copy.


def test_single_env_borrower_is_determined(tmp_path):
    # PC-2 (a): one non-root writer.
    put(tmp_path, {ANT: [row("shared", source="env:ANTHROPIC_API_KEY",
                             secret_fingerprint=fingerprint("fixture original"))]})
    alpha = home(tmp_path, "alpha")
    env(alpha, ANTHROPIC_API_KEY="fixture alpha")
    put(alpha)
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    assert not result.owed
    assert rows(tmp_path, ANT)[0]["secret_fingerprint"] == fingerprint("fixture alpha")


# --- P4-03: unrelated Anthropic grants that share a file are separate components ------------


def test_disjoint_anthropic_grant_is_adopted_beside_an_order_dependent_one(tmp_path):
    # v2026.9.21 G:272-294,441-466: a profile copy of a root grant (same ID) is stripped and
    # its strictly fresher material adopted. The two equal-score copies of `shared` disagree on
    # the material that wins (order-dependent: withheld); gamma's copy of `independent` is the
    # only one, so every order adopts it (score 30) and strips gamma's copy. The tagged rank
    # (P:2454-2475) leaves the already dense priorities alone.
    put(tmp_path, {ANT: [grant("shared", "fixture original", 10),
                         grant("independent", "fixture original other", 9, priority=1)]})
    alpha, beta, gamma = (home(tmp_path, name) for name in ("alpha", "beta", "gamma"))
    put(alpha, {ANT: [grant("shared", "fixture first", 20)]})
    put(beta, {ANT: [grant("shared", "fixture second", 20)]})
    put(gamma, {ANT: [grant("independent", "fixture third", 30)]})
    outcomes = set()
    for order in permutations([(0, 20, "first"), (0, 20, "second"), (1, 30, "third")]):
        scores, values = [10, 9], ["original", "original other"]
        for index, score, value in order:
            if score > scores[index]:
                scores[index], values[index] = score, value
        outcomes.add((tuple(scores), tuple(values)))
    assert {values[1] for _, values in outcomes} == {"third"}
    assert len({values[0] for _, values in outcomes}) == 2
    before = [(path / "auth.json").read_bytes() for path in (alpha, beta)]
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    root_rows = rows(tmp_path, ANT)
    assert [r["last_refresh"] for r in root_rows] == [10, 30]
    assert root_rows[1]["refresh_token"] == "fixture third"
    assert [r["priority"] for r in root_rows] == [0, 1]
    assert rows(gamma, ANT) == []
    assert [(path / "auth.json").read_bytes() for path in (alpha, beta)] == before
    assert owed(result) == [("pool-open", ALPHA_BETA)]


def test_local_anthropic_rank_proceeds_beside_a_withheld_grant(tmp_path):
    put(tmp_path, {ANT: [grant("shared", "fixture original", 10)]})
    alpha, beta, gamma = (home(tmp_path, name) for name in ("alpha", "beta", "gamma"))
    put(alpha, {ANT: [grant("shared", "fixture first", 20)]})
    put(beta, {ANT: [grant("shared", "fixture second", 20)]})
    put(gamma, {ANT: [row("local", priority=3)]})
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    assert rows(gamma, ANT)[0]["priority"] == 0  # v2026.9.21 P:2454-2475 dense manual rank.
    assert rows(tmp_path, ANT)[0]["last_refresh"] == 10
    assert owed(result) == [("pool-open", ALPHA_BETA)]


# --- P4-02: an unrelated deeply nested value does not stop the heal --------------------------


def test_deeply_nested_unrelated_field_is_kept_and_the_clone_stripped(tmp_path):
    # v2026.9.21 G:414-427,608-635: the heal loads the JSON, strips the clone (same ID, equal
    # freshness: nothing adopted) and saves the document with its other fields. Depth 5000 is
    # far beyond the interpreter's recursion limit for Python-level recursion.
    depth = 5000
    put(tmp_path, {CODEX: [grant("same", "fixture original", 10)]})
    alpha = home(tmp_path, "alpha")
    put(alpha, {CODEX: [grant("same", "fixture original", 10)]})
    text = (alpha / "auth.json").read_text(encoding="utf-8")
    nested = "[" * depth + "0" + "]" * depth
    (alpha / "auth.json").write_text(text[:-1] + ', "fixture extension": ' + nested + "}", encoding="utf-8")
    root_before = (tmp_path / "auth.json").read_bytes()
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    assert not result.owed
    assert (tmp_path / "auth.json").read_bytes() == root_before
    document = stored(alpha)
    assert CODEX not in document["credential_pool"]
    assert json.dumps(document["fixture extension"], separators=(",", ":")) == nested


# --- P4-04: damage without a pending save, one report per physical store --------------------


@pytest.mark.parametrize(
    "source,target", [("0.20.0", "0.20.1"), ("0.21.0", "0.21.1"), ("0.21.3", "0.21.4"), ("0.21.4", "0.21.5")]
)
def test_incomparable_priorities_stop_the_open_without_a_save(tmp_path, source, target):
    # The tagged pool constructor sorts by priority on every load (v2026.8.13 P:633-636;
    # v2026.9.7 P:919-922; v2026.9.21 P:982-985): an int and a string raise out of load_pool.
    put(tmp_path, {XAI: [row("a", priority=0), row("b", priority="fixture wrong type")]})
    before = (tmp_path / "auth.json").read_bytes()
    result, _ = execute(tmp_path, source, target)
    assert (tmp_path / "auth.json").read_bytes() == before
    assert owed(result) == [("damaged", f"A03: root/auth.json: {UNREADABLE}")]


def test_each_damaged_store_is_reported_once_by_name(tmp_path):
    # Two profile stores whose typed load raises (non-mapping rows, v2026.9.21 P:2997 from_dict),
    # one store that loads: two reports naming the stores, and the third store's rank proceeds.
    put(tmp_path)
    alpha, beta, gamma = (home(tmp_path, name) for name in ("alpha", "beta", "gamma"))
    put(alpha, {ANT: [42]})
    put(beta, {ANT: [False]})
    put(gamma, {ANT: [row("valid", priority=3)]})
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    assert sorted(owed(result)) == [
        ("damaged", f"A03: profile:alpha/auth.json: {UNREADABLE}"),
        ("damaged", f"A03: profile:beta/auth.json: {UNREADABLE}"),
    ]
    assert rows(gamma, ANT)[0]["priority"] == 0


def test_borrowers_of_a_damaged_root_slice_share_its_report(tmp_path):
    # Borrowers load the same root rows (v2026.9.21 A:870-894) and stop on the same content:
    # the affected store is the root's, reported once.
    put(tmp_path, {XAI: [row("a", priority=0), row("b", priority="fixture wrong type")]})
    for name in ("alpha", "beta"):
        path = home(tmp_path, name)
        put(path)
        env(path, XAI_API_KEY="fixture unrelated")
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    assert owed(result) == [("damaged", f"A03: root/auth.json: {UNREADABLE}")]


# --- P4-05: an explicit opt-out deletes claude_code even when the OAuth value is unknown -----


@pytest.mark.parametrize("source,target,deleted", [
    ("0.21.3", "0.21.4", True), ("0.21.4", "0.21.5", True), ("0.21.2", "0.21.3", False),
])
def test_opt_out_drops_external_login_on_a_dotenv_oauth_miss(tmp_path, source, target, deleted):
    # v2026.9.21 P:2535-2553 (same at v2026.9.24): with an API key, the OAuth value may still
    # come from the process environment (unknown). If it is absent, P:2538 drops hermes_pkce and
    # claude_code; if present, P:2553 drops claude_code under `adopt_external_logins: false`
    # (agent/credential_sources.py:32-49, from 0.21.4). claude_code goes either way; hermes_pkce
    # stays unknown. Before 0.21.4 there is no opt-out.
    put(tmp_path, {ANT: [row("pkce", source="hermes_pkce", kind="oauth"),
                         row("external", priority=1, source="claude_code", kind="oauth")]},
        active_provider=ANT)
    env(tmp_path, ANTHROPIC_API_KEY="fixture api")
    (tmp_path / "config.yaml").write_text("auth:\n  adopt_external_logins: false\n", encoding="utf-8")
    result, _ = execute(tmp_path, source, target)
    assert not result.owed
    kept = {r["source"]: r["id"] for r in rows(tmp_path, ANT)}
    assert kept.pop("env:ANTHROPIC_API_KEY")  # The dotenv key itself is seeded (P:2391-2447).
    expected = {"hermes_pkce": "pkce"} | ({} if deleted else {"claude_code": "external"})
    assert kept == expected


# --- P4-06 (a): a profile without own rows saves the root rows it loaded --------------------


@pytest.mark.parametrize("source,target,provider,copied", [
    ("0.20.0", "0.20.1", ANT, True),          # before the write-through: every provider
    ("0.21.3", "0.21.4", "openrouter", True),  # not single-use: no write-through
    ("0.21.3", "0.21.4", ANT, False),          # single-use: written through to the root
])
def test_borrowed_rows_are_saved_where_the_release_saves_them(tmp_path, source, target, provider, copied):
    # v2026.8.13 A:1574-1618 / v2026.9.21 A:870-894 read the root rows; the dotenv seed changes
    # the load; v2026.9.21 P:905-929 sends single-use rows back to the root (update-only, the new
    # seed row has no root ID), everything else to the active (profile) store.
    key = {ANT: "ANTHROPIC_API_KEY", "openrouter": "OPENROUTER_API_KEY"}[provider]
    put(tmp_path, {provider: [row("root-row")]})
    before = (tmp_path / "auth.json").read_bytes()
    alpha = home(tmp_path, "alpha")
    put(alpha)
    env(alpha, **{key: "fixture local"})
    result, _ = execute(tmp_path, source, target, machine=ids(0x500000))
    assert not result.owed
    local = rows(alpha, provider)
    if copied:
        assert (tmp_path / "auth.json").read_bytes() == before
        assert [(r["id"], r["source"]) for r in local] == [("root-row", "manual"), ("500000", f"env:{key}")]
    else:
        assert local == []
        # The new seed makes the load "changed" (P:3018-3020), so the borrowed row goes back as its
        # to_dict() form (P:275-286 adds label and the cleared status fields; P:876-890 saves when
        # it differs from the disk row). Only that row: the seed row has no root ID.
        assert [(r["id"], r["source"], r["label"], r["access_token"]) for r in rows(tmp_path, provider)] == [
            ("root-row", "manual", "manual", ""),
        ]


# --- P4-06 (b): a 0.21.1 block fold of one account is reported (A32) -------------------------


def test_same_account_block_fold_is_reported_at_0211(tmp_path):
    # v2026.9.7 G:274-300: two device blocks with no conflicting identity are folded, the older
    # dropped. Distinct material with one account identity is two sign-ins of one account (A32).
    # Placeholder claims only (no header or signature).
    claim = "." + base64.urlsafe_b64encode(b'{"sub":"fixture account"}').decode().rstrip("=") + "."
    suppressed = {"suppressed_sources": {CODEX: ["device_code"]}}
    put(tmp_path, blocks={CODEX: {"tokens": {"access_token": claim, "refresh_token": "fixture first"},
                                  "last_refresh": 20}}, **suppressed)
    alpha = home(tmp_path, "alpha")
    put(alpha, blocks={CODEX: {"tokens": {"access_token": claim + "x", "refresh_token": "fixture second"},
                               "last_refresh": 10}}, **suppressed)
    result, _ = execute(tmp_path, "0.21.0", "0.21.1")
    assert CODEX not in stored(alpha)["providers"]
    assert stored(tmp_path)["providers"][CODEX]["tokens"]["refresh_token"] == "fixture first"
    fold = "Two sign-ins of one account were joined into the main profile's sign-in, as Hermes 0.21.1 does."
    assert owed(result) == [("pool-open", f"auth.json#openai-codex: {fold}")]
