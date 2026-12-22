"""PC-6: stored content of any JSON shape gets the release's outcome, never a rollback.

The tagged opener stops for a provider when `PooledCredential.from_dict` or a later typed
step raises on a stored value (v2026.9.21 agent/credential_pool.py:2985-3057); the raw heal
has already committed (hermes_cli/auth_oauth_grants.py:608-635). The tool reports damage
for that store, publishes the committed raw prefix, and lets other stores and the release
pair proceed. Generator: review 3's hostile corpus (60 installations x 6 targets, fixed seed),
re-implemented here; every value is a placeholder.
"""

import json
from random import Random

import pytest
from test_pool_open import execute
from test_review_repairs import put

from hermes_upgrade.engine.api import UpgradeError

CODEX, XAI, ANTHROPIC = "openai-codex", "xai-oauth", "anthropic"
TARGETS = {"0.20.1": "0.20.0", "0.21.0": "0.20.6", "0.21.1": "0.21.0", "0.21.3": "0.21.2",
           "0.21.4": "0.21.3", "0.21.5": "0.21.4"}
FIELDS = (
    "id", "label", "auth_type", "priority", "source", "access_token", "refresh_token", "last_status",
    "last_status_at", "last_error_code", "last_error_reason", "last_error_message", "last_error_reset_at",
    "base_url", "expires_at", "expires_at_ms", "last_refresh", "agent_key", "request_count",
    "model_cooldowns", "status_cleared_at", "secret_fingerprint", "failure_reason", "custom_field",
)
PER_TARGET = 60


TIME_LIMIT = 30  # seconds per installation; see conftest.py


def installation(rng: Random) -> dict:
    def value(field, k):
        tag = f"PLACEHOLDER-{field.replace('_', '')}{k}"
        return rng.choice([tag, [tag], {"v": tag}, tag + "Z", f"2026-13-45T{tag}", 3, None, True, -1.5])

    homes = {}
    for name in [None, *[f"p{j}" for j in range(rng.choice([0, 1, 2]))]]:
        pool = {}
        for provider in rng.sample([CODEX, XAI, ANTHROPIC, "openrouter", "nous", "custom:x"], 3):
            rows = []
            for k in range(rng.choice([1, 2])):
                row = {field: value(field, k) for field in rng.sample(FIELDS, rng.randint(2, 10))}
                if rng.random() < 0.6:
                    row["source"] = rng.choice(
                        ["manual", "device_code", "hermes_pkce", "env:OPENROUTER_API_KEY"]
                    )
                if rng.random() < 0.5:
                    row["id"] = f"i{k}"
                if rng.random() < 0.5:
                    row["priority"] = k
                rows.append(row)
            if rng.random() < 0.15:  # a non-mapping row and a non-list slice
                rows.append(rng.choice([42, "PLACEHOLDER-row", [], None]))
            pool[provider] = rows if rng.random() >= 0.05 else {"PLACEHOLDER": rows}
        providers = {}
        if rng.random() < 0.5:
            providers[rng.choice([CODEX, XAI, "nous", "minimax-oauth"])] = {
                "tokens": {
                    "access_token": value("blockaccess", 0), "refresh_token": value("blockrefresh", 0),
                },
                "access_token": value("nousaccess", 0), "expires_at": value("blockexpiry", 0),
                "last_refresh": value("blockrefreshat", 0), "label": value("blocklabel", 0)}
        auth = {"providers": providers, "credential_pool": pool, "updated_at": value("updatedat", 0)}
        files: dict[str, object] = {"auth.json": auth}
        if rng.random() < 0.3:
            files[".anthropic_oauth.json"] = {"accessToken": value("pkceaccess", 0),
                                              "refreshToken": value("pkcerefresh", 0),
                                              "expiresAt": value("pkceexpiry", 0)}
        if rng.random() < 0.3:
            files[".env"] = "OPENROUTER_API_KEY=PLACEHOLDER-envkey\nANTHROPIC_API_KEY=PLACEHOLDER-envanth\n"
        homes[name] = files
    return {"homes": homes, "start": rng.choice([None, True])}


def cases():
    for target, source in TARGETS.items():
        rng = Random(f"PC-6-{target}")
        for number in range(PER_TARGET):
            yield pytest.param(source, target, installation(rng), id=f"{target}-{number:02}")


@pytest.mark.parametrize("source,target,spec", list(cases()))
def test_hostile_installation_never_rolls_back(tmp_path, source, target, spec, monkeypatch):
    monkeypatch.setattr("os.fsync", lambda fd: None)  # durability is the engine's tests' concern
    for name, files in spec["homes"].items():
        home = tmp_path if name is None else tmp_path / "profiles" / name
        home.mkdir(parents=True, exist_ok=True)
        if name is not None:
            (home / "config.yaml").write_text("{}\n")
        for file, payload in files.items():
            if isinstance(payload, str):
                (home / file).write_text(payload)
            else:
                put(home / file, payload)
    for _ in range(2):
        try:
            result, _ = execute(tmp_path, source, target, modeled_start=spec["start"])
        except UpgradeError as exc:  # a rolled-back pair is exactly what PC-6 rules out
            pytest.fail(f"{type(exc).__name__}: {exc}")
        assert all("PLACEHOLDER" not in item.message for item in result.owed)
        # P4-04: one damage report per physical store, naming that store and nothing else.
        stores = {"root" if name is None else f"profile:{name}" for name in spec["homes"]}
        named = [item.message.split("/auth.json: ")[0].removeprefix("A03: ")
                 for item in result.owed if item.message.startswith("A03: ")]
        assert set(named) <= stores and len(named) == len(set(named))


@pytest.mark.parametrize("pair", [("0.20.6", "0.21.0"), ("0.21.0", "0.21.1"), ("0.21.1", "0.21.2"),
                                  ("0.21.3", "0.21.4"), ("0.21.4", "0.21.5")])
@pytest.mark.parametrize("where", ["root", "profile"])
def test_non_mapping_anthropic_row_is_damage_not_rollback(tmp_path, pair, where):
    # Review 3 F1: v2026.9.21 P:2997 `from_dict` -> `payload.get` raises for a
    # non-mapping row; only that store's anthropic open stops.
    home = tmp_path if where == "root" else tmp_path / "profiles" / "p"
    put(tmp_path / "auth.json", {"providers": {}, "credential_pool": {}})
    put(home / "auth.json", {"providers": {}, "credential_pool": {ANTHROPIC: [42]}})
    before = (home / "auth.json").read_bytes()
    result, _ = execute(tmp_path, *pair)
    assert [item.kind for item in result.owed] == ["damaged"]
    assert (home / "auth.json").read_bytes() == before


@pytest.mark.parametrize("pair", [("0.21.0", "0.21.1"), ("0.21.3", "0.21.4"), ("0.21.4", "0.21.5")])
def test_typed_stop_keeps_raw_heal_and_other_providers(tmp_path, pair):
    # The tag commits the raw heal (v2026.9.21 G:608-635), then the typed open
    # raises in `_normalize_pool_priorities` (P:2454-2460 sorts the manual
    # anthropic rows by priority, int against str; called at :3043 on every load).
    # Other providers of the same home are separate load_pool calls.
    old = {"id": "r", "source": "manual", "auth_type": "oauth", "priority": 0,
           "access_token": "PLACEHOLDER-A", "refresh_token": "PLACEHOLDER-B", "last_refresh": 10}
    odd = [{"id": "s", "source": "manual", "auth_type": "api_key", "priority": "PLACEHOLDER-P",
            "access_token": "PLACEHOLDER-S"},
           {"id": "t", "source": "manual", "auth_type": "api_key", "priority": 1,
            "access_token": "PLACEHOLDER-T"}]
    profile = tmp_path / "profiles" / "p" / "auth.json"
    put(profile, {"providers": {}, "credential_pool": {
        ANTHROPIC: [{**old, "refresh_token": "PLACEHOLDER-C", "last_refresh": 20}, *odd],
        CODEX: [{"id": "o", "source": "manual", "auth_type": "oauth", "priority": 0,
                 "access_token": "PLACEHOLDER-O", "refresh_token": "PLACEHOLDER-Q", "last_refresh": 5}],
    }})
    put(tmp_path / "auth.json", {"providers": {}, "credential_pool": {
        ANTHROPIC: [old],
        CODEX: [{"id": "o", "source": "manual", "auth_type": "oauth", "priority": 0,
                 "access_token": "PLACEHOLDER-O", "refresh_token": "PLACEHOLDER-R", "last_refresh": 1}],
    }})
    evidence = None
    if pair[1] == "0.21.1":
        from test_model_corpus import dated
        evidence = dated(tmp_path, ANTHROPIC)
    result, _ = execute(tmp_path, *pair, evidence=evidence)
    assert [item.kind for item in result.owed] == ["damaged"]
    root = json.loads((tmp_path / "auth.json").read_bytes())
    assert root["credential_pool"][ANTHROPIC][0]["refresh_token"] == "PLACEHOLDER-C"  # raw prefix published
    assert root["credential_pool"][CODEX][0]["refresh_token"] == "PLACEHOLDER-Q"  # other provider proceeds
    local = json.loads(profile.read_bytes())
    assert local["credential_pool"][ANTHROPIC] == odd  # copy stripped, typed changes withheld
    assert CODEX not in local["credential_pool"]
