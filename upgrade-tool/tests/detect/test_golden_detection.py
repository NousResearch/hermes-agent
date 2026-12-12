"""Per-datum evidence against settled histories, not release labels on whole trees."""

import json
import re
from functools import cache, lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from harness import _entry_diff, _select, lineages, snapshot, stage
from test_detection import tree

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.versions import index_of

BASE = RELEASES[0]
PROMPT = ".skills_prompt_snapshot.json"
LEDGER = "state.db:delivery_obligations"
# First writers of durable shapes (independent of detector implementation).
# The last change can be later: e.g. chmod or a row backfill is not DDL.
CORE = (
    "0.20.1 0.20.2 0.20.6 0.21.0 0.21.1 0.21.2 0.21.4 0.21.5 0.21.6 0.22.1 0.22.3 0.23.1 0.23.2 0.23.6 1.0.0"
)
HOSTED = "0.22.6 0.22.7 1.0.1"
LADDERS = {
    "config.yaml": (
        "config-migration",
        "0.20.1 0.20.2 0.20.5 0.20.6 0.21.1 0.21.2 0.21.3 0.21.4 0.21.5 "
        "0.21.6 0.22.1 0.22.6 0.23.1 0.23.3 0.23.6 1.0.0",
    ),
    "cache/schema_columns.json": (
        "state-open",
        "0.20.1 0.20.2 0.20.6 0.21.0 0.21.1 0.21.2 0.21.4 0.21.6 0.22.1 0.22.3 0.23.2 0.23.3 1.0.0",
    ),
    "state.db": ("state-open", CORE),
    "shared-state.db": ("room-open", "0.21.0 0.21.4 0.22.1 0.22.6 0.22.7 0.23.1 1.0.1"),
    LEDGER: ("delivery-ledger", "0.20.6"),
    "state.db:hosted_rooms": ("room-open", "0.21.0 0.22.7 0.23.1"),
    "shared-state.db:hosted_rooms": ("room-open", "0.21.0 0.21.4 0.22.7 0.23.1"),
    "room": ("room-replay", "0.21.0 0.22.1 0.23.1"),
    "kanban.db": ("board-open", "0.20.1 0.21.1 0.21.4 1.0.0"),
    "cron/executions.db": ("executions-open", "0.20.6 0.21.1 0.21.2 0.21.4 0.21.6 0.22.6"),
    "cron/notepad.db": ("notepad-open", "0.20.1"),
    "cron/deliveries.db": ("deliveries-open", "0.21.1 0.21.4"),
    "response_store.db": ("responses-open", "0.22.1"),
    "runs_idempotency.db": ("idempotency-open", "0.21.0"),
    "telemetry/shared_metrics/metrics.sqlite3": ("metrics-open", "0.20.1 0.21.1"),
    "projects.db": ("projects-open", ""),
    "verification_evidence.db": ("verification-open", ""),
    "gateway/discord_message_recovery.db": ("discord-open", ""),
    "install_id": ("install-identity", "0.20.4"),
    "relay-plugins.toml": ("relay-exporters", "0.21.4"),
    ".env": ("relay-exporters", "0.21.4"),
    PROMPT: ("prompt-index", "0.21.5 0.21.6 0.22.6"),
    "auth.json": ("auth-open", ""),
    "sessions/sessions.json": ("route-load", ""),
    "cron/jobs.json": ("jobs-load", ""),
    "channel_directory.json": ("channel-index", ""),
    "gateway_state.json": ("container-intent", ""),
    "SOUL.md": ("stock-persona", ""),
    "ui-preferences.json": ("desktop-lift", "0.22.6"),
    "gateway-connections.json": ("desktop-lift", "0.23.1"),
    "gateway-connection-tokens.json": ("desktop-lift", "0.23.1"),
}


@cache
def drivers():
    text = (Path(__file__).parents[2] / "docs/golden/DRIVER.md").read_text(encoding="utf-8")
    result = {}
    for section in text.split("\n## ")[1:]:
        release = section.split()[0]
        if release not in RELEASES:
            continue
        opened = set()
        for name, status, scope in re.findall(r"^\|([^|\n]+)\|([^|\n]+)\|([^|\n]+)\|", section, re.M):
            if status == "EXERCISED":
                opened.update((name, who) for who in scope.split(", "))
            elif status == "FAILED" and "completed calls including retries" in scope:
                opened.update((name, who) for who in ("profile", "root"))
        result[release] = opened
    assert tuple(result) == RELEASES
    return result


def ladder(path, entry):
    if path.startswith("plugin-data/hermes-achievements/"):
        return "dashboard-" + Path(path).stem.replace("_", "-"), "0.20.4"
    if path.startswith("backups/config/"):
        return "config-backups", "0.21.3"
    if path.startswith("mcp-tokens/"):
        return (
            "normalize-client-method-open" if path.endswith(".client.json") else "bind-refresh-issuer-open"
        ), ""
    if path.startswith("plugins/hermes-achievements/"):
        return "dashboard-" + Path(path).stem.replace("_", "-"), ""
    if path.startswith("config.yaml.bak."):
        return "config-backups", ""
    if path.endswith("/board.json"):
        return "board-open", ""
    if path.startswith("platforms/pairing/"):
        return "pairing-open", ""
    if path.startswith("skills/"):
        return "skill-sync", ""
    if path.startswith("models/"):
        return "model-files", ""
    if path.startswith("checkpoints/"):
        return "checkpoint-open", ""
    if path.endswith("/kanban.db"):
        path = "kanban.db"
    if "#" in path:
        path = "room"
    owner, changes = LADDERS.get(path, ("", ""))
    if path == "state.db" and "hosted_rooms" in entry["tables"]:
        changes += " " + HOSTED
    if path == PROMPT:
        doc = json.loads(entry["text"])
        if doc["manifest"]:
            changes += " 0.21.4"
        if doc["manifest"] or "desc_limit" in doc:
            changes += " 0.23.4"
    return owner, changes


def members(raw):
    for full, entry in raw.items():
        if entry.get("dir"):
            continue
        home, path = (
            ("profile:fixture", full.removeprefix("profiles/fixture/"))
            if full.startswith("profiles/fixture/")
            else ("root", full)
        )
        yield (home, path), entry
        tables = entry.get("tables", {})
        if "delivery_obligations" in tables:
            ddl = [r for r in entry["sqlite_master"] if r["tbl_name"] == "delivery_obligations"]
            yield (home, LEDGER), (ddl, tables["delivery_obligations"])
        if "hosted_rooms" in tables:
            yield (home, path + ":hosted_rooms"), entry
        for row in tables.get("hosted_room_policy_transcript_state", {}).get("rows", []):
            yield (home, path + "#" + row["room_id"]), row


def changes(previous, current, release):
    left, right = (_select(d, ["**"], release) for d in (previous, current))
    for key in left.keys() | right.keys():
        path = key[0]
        if (
            key not in left
            or key not in right
            or (left[key] != right[key] and _entry_diff(path, left[key], right[key], release))
        ):
            yield path


def assert_archive_rounding(previous, current, release):
    for path in (PROMPT, "profiles/fixture/" + PROMPT):
        left, right = (_select(d, [PROMPT], release)[path, 0] for d in (previous, current))
        old, new = (json.loads(entry["text"].replace("<volatile>", "0")) for entry in (left, right))
        for signature in old["manifest"].values():
            signature[0] -= signature[0] % 1_000_000_000
        assert old == new, (release, path)


@lru_cache(maxsize=1)
def history(lineage):
    # Bounded memory: unpack once; retain only two logical dumps at a time.
    result = {}
    previous = {}
    last = {}
    for release in RELEASES[index_of(lineage.seed) :]:
        with TemporaryDirectory() as tmp:
            root = stage(lineage.name, release, Path(tmp))
            before = tree(root)
            report = detect(discover(root))
            assert tree(root) == before, (lineage.name, release)
            raw = snapshot(root)
        delta = set(changes(previous, raw, release))
        if (
            result
            and delta
            and report.floor == next(reversed(result.values()))[0].floor
            and lineage.kind == "rich"
        ):
            assert_archive_rounding(previous, raw, release)
        prior = dict(members(previous))
        truth = {}
        for key, entry in members(raw):
            home, path = key
            full = ("profiles/fixture/" if home != "root" else "") + path.removesuffix(":hosted_rooms")
            # Backup names are masked for comparisons, not for individual membership.
            if key not in prior or full in delta or (("#" in path or path == LEDGER) and entry != prior[key]):
                last[key] = release
            owner, steps = ladder(path, entry)
            opened = (owner, home.split(":")[0]) in drivers()[release]
            truth[key] = (last[key], opened, steps)
        result[release] = report, truth, delta
        previous = raw
    return result


@pytest.mark.parametrize(
    "lineage,release",
    [
        pytest.param(item, t, id=item.name + "/" + t)
        for item in lineages()
        for t in RELEASES[index_of(item.seed) :]
    ],
)
def test_stage(lineage, release):
    stages = history(lineage)
    result, truth, delta = stages[release]
    assert result.allowed and not result.unknown, (result.too_new, result.below_floor, result.unknown)
    assert index_of(result.start) <= index_of(release)
    for key, (last, opened, steps) in truth.items():
        path = key[1]
        if not (
            steps
            or path in LADDERS
            or path.endswith(".json")
            or path.startswith(("models/", "skills/.", "checkpoints/legacy-", "config.yaml.bak."))
        ):
            continue
        assert result.status(*key) != "absent", key
        level = result.level(*key)
        if level:
            assert index_of(level) <= index_of(last), (key, last, level, opened)
        # Seed writers can already supply a shape without the driver opening it.
        expected = {t for t in steps.split() if index_of(t) <= index_of(last)}
        if opened:
            assert not {t for t in steps.split() if index_of(last) < index_of(t) <= index_of(release)}, key
        row = next(d for d in result.data if d.key == key)
        assert {m.partition(":")[0] for m in row.markers} == expected, (key, last, opened)
        if expected:
            assert level == max(expected, key=index_of)
        elif path.endswith(".db") or path.endswith(".sqlite3") or path in (LEDGER, PROMPT, "config.yaml"):
            assert level == BASE, key
        else:
            assert level is None, key
    for d in result.data:
        assert d.key in truth, d
        if d.level:
            assert index_of(d.level) <= index_of(release), d
        if d.next_change:
            assert index_of(result.start) < index_of(d.next_change), d
        future = [t for t in truth[d.key][2].split() if index_of(t) > index_of(truth[d.key][0])]
        assert d.next_change == min(future, key=index_of, default=None), d
    if lineage.kind == "fresh":
        assert result.status("root", "config.yaml") == "absent"
    if lineage.kind == "rich" and lineage.seed == BASE:
        expected_start = max(
            (t for t, (_, _, paths) in stages.items() if paths and index_of(t) <= index_of(release)),
            key=index_of,
        )
        assert result.start == expected_start, delta
    elif lineage.kind == "rich" and release != lineage.seed:
        prior = stages[RELEASES[index_of(release) - 1]][0]
        if delta and result.floor == prior.floor:
            # Only the first extraction can drop fractional skill mtime.
            # Prove the exact artifact rather than hiding a changed path.
            assert set(delta) == {PROMPT, "profiles/fixture/" + PROMPT}
            assert RELEASES[index_of(release) - 1] == lineage.seed
    # On a settled home every dated surface has its own ladder. A newer
    # witness must not pull a genuinely lagging physical file forward.
    assert result.floor
    lagging = [
        d.level or BASE
        for d in result.data
        if d.next_change and index_of(d.next_change) <= index_of(result.floor)
    ]
    assert result.start == min(lagging, key=index_of, default=result.floor)
