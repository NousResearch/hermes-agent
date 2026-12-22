"""PC-9: compare isolated raw heals, not the typed seed/prune machinery."""

from dataclasses import replace
from datetime import UTC, datetime
from random import Random

import pytest
from tag_model import outcomes
from test_pool_open import execute
from test_review_repairs import put, view

from hermes_upgrade.detect import detect
from hermes_upgrade.detect.report import Datum
from hermes_upgrade.engine.home import discover
from hermes_upgrade.passes.machine import Machine

SINGLE = ".anthropic_oauth.json"
PROVIDERS = ("openai-codex", "xai-oauth", "anthropic")
STAMPS = (None, 10, 20, "20", 30, "2026-01-01T00:00:00Z", 1800000000000)


TIME_LIMIT = 20  # seconds per installation; see conftest.py


def row(rng, name, priority=0):
    result = {
        "id": name,
        "source": "manual",
        "auth_type": "oauth",
        "priority": priority,
        "access_token": "PLACEHOLDER-" + rng.choice("ABCD"),
        "refresh_token": "PLACEHOLDER-" + rng.choice("EFGH"),
        "label": f"local-{name}",
        "last_status": "dead",
        "last_error_code": 401,
    }
    for key in rng.sample(["last_refresh", "expires_at_ms", "expires_at"], rng.randint(0, 3)):
        result[key] = rng.choice(STAMPS)
    return result


def installation(rng, provider, number):
    mode = number % 10
    # One root grant unless a block couples the whole provider. Thus an
    # ambiguous round can never have a second, independently writable grant.
    anthropic = provider == "anthropic"
    blocked = not anthropic and mode in (3, 4, 5, 6)
    suppress = ["device_code", "model_config"]
    if anthropic:
        suppress += [
            "hermes_pkce",
            "claude_code",
            "env:ANTHROPIC_API_KEY",
            "env:ANTHROPIC_TOKEN",
            "env:CLAUDE_CODE_OAUTH_TOKEN",
        ]
    homes = {}
    profiles = 1 if mode == 9 else rng.randint(2 if mode in (1, 2) else 1, 3)
    for index in range(profiles + 1):
        name = f"p{index}" if index else "root"
        item = row(rng, "owner" if not index or rng.randrange(3) == 0 else name)
        item["label"] = f"{name}-{number}"
        rows = [item]
        if mode == 0 or (index and mode == 7):  # No fork: even a copied id is inert.
            item["auth_type"] = "api_key"
            item.pop("refresh_token")
        elif mode in (1, 2):
            # Equal-date competing successors, by stable id or a transient link.
            for field in ("expires_at", "expires_at_ms"):
                item.pop(field, None)
            item.update(
                last_refresh=20 if index else 10,
                id="owner" if mode == 1 else name,
                access_token=f"PLACEHOLDER-A-{name}",
                refresh_token=f"PLACEHOLDER-E-{name}",
            )
            if mode == 2:
                item["access_token" if index == 1 else "refresh_token"] = "PLACEHOLDER-LINK"
                if not index:
                    item["access_token"] = "PLACEHOLDER-LINK"
        elif blocked and (mode == 5 or (mode == 4 and not index)):
            rows.append(row(rng, "another", 1))
        elif mode == 6 and not index:
            rows = []
        if mode == 9 and not anthropic and index:
            # The first row can only attach after the second updates root.
            item.update(id=name, access_token="PLACEHOLDER-N", refresh_token="PLACEHOLDER-O")
            rows.append({**row(rng, "owner", 1), "access_token": "PLACEHOLDER-N", "expires_at": 1900000000})
        blocks = {}
        if blocked and (not index or rng.randrange(4)):
            blocks[provider] = {
                "tokens": {
                    "access_token": "PLACEHOLDER-" + rng.choice("IJ"),
                    "refresh_token": f"PLACEHOLDER-K-{name}",
                    "expires_at": rng.choice(STAMPS),
                },
                "last_refresh": rng.choice(STAMPS),
                "label": name,
            }
        doc = {
            "version": 1,
            "credential_pool": {provider: rows} if rows else {},
            "providers": blocks,
            "suppressed_sources": {provider: suppress},
        }
        homes[name] = {"auth.json": doc}
        if anthropic and mode in (3, 4, 5, 6) and (mode == 3 or rng.randrange(3)):
            homes[name][SINGLE] = {
                "accessToken": f"PLACEHOLDER-L-{name}",
                "refreshToken": f"PLACEHOLDER-M-{name}",
                "expiresAt": rng.choice([10, 20, 30, 1800000000000]),
            }
    return homes


def cases():
    for minor in range(1, 6):
        target = f"0.21.{minor}"
        rng = Random(f"PC-9-{target}")
        for number in range(300):
            provider = PROVIDERS[number % 3]
            homes = installation(rng, provider, number)
            yield pytest.param(
                f"0.21.{minor - 1}", target, provider, homes, id=f"{target}-{provider}-{number:03}"
            )


def dated(root, provider):
    install = discover(root)
    observed = detect(install)
    facts = tuple(
        Datum(home.id, path, "known", "0.21.0", None, ())
        for home in install.homes
        for path in ("auth.json", f"auth.json#{provider}")
    )
    return replace(observed, data=(*facts, *observed.data))


def snapshot(paths):
    return {
        (name, file): (home / file).read_bytes()
        for name, home in paths.items()
        for file in ("auth.json", SINGLE)
        if (home / file).exists()
    }


@pytest.mark.parametrize("source,target,provider,homes", list(cases()))
def test_raw_round(tmp_path, source, target, provider, homes, monkeypatch):
    # Exercise real publication but not crash durability (covered by engine tests).
    monkeypatch.setattr("os.fsync", lambda fd: None)
    paths = {name: tmp_path if name == "root" else tmp_path / "profiles" / name for name in homes}
    for name, files in homes.items():
        for file, payload in files.items():
            put(paths[name] / file, payload)
    machine = replace(
        Machine.current(), now=lambda: datetime(2026, 10, 1, tzinfo=UTC), new_uuid_hex=lambda: "a" * 32
    )
    for turn in (1, 2):
        before = snapshot(paths)
        expected = outcomes(homes, provider, target)
        evidence = dated(tmp_path, provider) if target == "0.21.1" else None
        result, _ = execute(tmp_path, source, target, machine=machine, evidence=evidence)
        messages = [item.message for item in result.owed]
        assert all("PLACEHOLDER" not in message for message in messages)
        after = snapshot(paths)
        if len(expected) > 1:
            (message,) = messages
            assert provider in message and "Withheld cross-home grant changes" in message
            assert before == after
            return
        assert not messages  # No conservative holds in these enumerated installations.
        (predicted,) = expected
        actual = {name: {} for name in paths}
        for name, file in after:
            payload = view(paths[name] / file)
            if file == "auth.json":
                payload.pop("updated_at", None)
            actual[name][file] = payload
        assert actual == predicted, turn
        if predicted == homes:
            assert before == after
        homes = predicted


# P4-03 / P4-08: two grants of one provider whose profile copies never meet. Strict matching
# (0.21.2 onward; v2026.9.11 G:270-292) gives each grant its own component, so the release's
# result for one grant is published even where the other one is order-dependent and withheld.
# Expected values come from the independent model, run on each grant's sub-installation.
# (0.21.1 is excluded: its broad fallback can match any OAuth row, v2026.9.7 G:186-221.)
def split_installation(rng, provider, number):
    def copy(name, ident, score):
        # Each grant has its own material (distinct sign-ins never share tokens); copies of one
        # grant may or may not share it.
        item = row(rng, ident)
        for field in ("expires_at", "expires_at_ms"):
            item.pop(field, None)
        item.update(label=f"{name}-{number}", last_refresh=score)
        item.update({key: f"{item[key]}-{ident}" for key in ("access_token", "refresh_token")})
        return item

    suppress = ["device_code", "model_config"]
    if provider == "anthropic":
        suppress += ["hermes_pkce", "claude_code", "env:ANTHROPIC_API_KEY", "env:ANTHROPIC_TOKEN",
                     "env:CLAUDE_CODE_OAUTH_TOKEN"]

    def doc(rows):
        return {"auth.json": {"version": 1, "credential_pool": {provider: rows} if rows else {},
                              "providers": {}, "suppressed_sources": {provider: suppress}}}

    first, second = copy("root", "first", 10), {**copy("root", "second", 10), "priority": 1}
    first_homes = {f"a{i}": doc([copy(f"a{i}", "first", rng.choice((5, 10, 20, 30)))])
                   for i in range(rng.randint(2, 3))}
    second_homes = {"b0": doc([copy("b0", "second", rng.choice((5, 10, 20, 30)))])}
    return (
        {"root": doc([first, second]), **first_homes, **second_homes},
        {"root": doc([first]), **first_homes},
        {"root": doc([second]), **second_homes},
    )


def split_cases():
    for minor in range(2, 6):
        target = f"0.21.{minor}"
        rng = Random(f"P4-03-{target}")
        for number in range(30):
            provider = PROVIDERS[number % 3]
            yield pytest.param(
                f"0.21.{minor - 1}", target, provider, *split_installation(rng, provider, number),
                id=f"{target}-{provider}-{number:03}",
            )


@pytest.mark.parametrize("source,target,provider,homes,first,second", list(split_cases()))
def test_independent_grant_proceeds(tmp_path, source, target, provider, homes, first, second, monkeypatch):
    monkeypatch.setattr("os.fsync", lambda fd: None)
    paths = {name: tmp_path if name == "root" else tmp_path / "profiles" / name for name in homes}
    for name, files in homes.items():
        for file, payload in files.items():
            put(paths[name] / file, payload)
    first_outcomes, (second_outcome,) = outcomes(first, provider, target), outcomes(second, provider, target)
    held = len(first_outcomes) > 1
    expected = {name: files for name, files in (first if held else first_outcomes[0]).items()}
    expected.update({name: files for name, files in second_outcome.items() if name != "root"})
    root_doc = second_outcome["root"]["auth.json"]
    rows = [*expected["root"]["auth.json"]["credential_pool"][provider],
            *root_doc["credential_pool"][provider]]
    expected["root"] = {"auth.json": {**root_doc, "credential_pool": {provider: rows}}}
    machine = replace(
        Machine.current(), now=lambda: datetime(2026, 10, 1, tzinfo=UTC), new_uuid_hex=lambda: "a" * 32
    )
    result, _ = execute(tmp_path, source, target, machine=machine)
    messages = [item.message for item in result.owed]
    if held:
        names = ", ".join(["root", *(f"profile:{name}" for name in sorted(first) if name != "root")])
        assert messages == [f"auth.json#{provider}: Withheld cross-home grant changes ({names})."]
    else:
        assert not messages
    actual = {}
    for name, path in paths.items():
        payload = view(path / "auth.json")
        payload.pop("updated_at", None)
        actual[name] = {"auth.json": payload}
    assert actual == expected
