"""Exact file images, including modes. Only replay actual writes, not arbitrary authored inputs.

The fixture's snapshots supply volatile inputs (clocks, file stats, UUIDs), not masks. SQL stores
including cron executions are not JSON writer inputs. Test the rich seed's generated files too;
its authored inputs predate settlement and have no incoming edge.
"""

import json
import re
import tarfile
import tomllib
from functools import cache
from pathlib import PurePosixPath

import pytest
from harness import DATA, lineages, pairs
from ruamel.yaml.constructor import DuplicateKeyError

from hermes_upgrade import RELEASES
from hermes_upgrade.lib import yamlio
from hermes_upgrade.lib.writers import POSIX, Image, config, dotenv, jsonfiles, since, text
from hermes_upgrade.lib.writers.relay import relay_toml

CONFIG = "config.yaml"
JOBS = "cron/jobs.json"
SCHEMA = "cache/schema_columns.json"
SOUL = "SOUL.md"
PROMPT = ".skills_prompt_snapshot.json"
RELAY = "relay-plugins.toml"
GOOD = "backups/config/config.yaml.good."
LOOSE = "config.yaml.bak.20200101-000000"
PROFILE = "profiles/fixture/"
GENERATED = {
    JOBS,
    SCHEMA,
    PROMPT,
    "channel_directory.json",
    "auth.json",
    "sessions/sessions.json",
    "gateway_state.json",
    "skills/.sync_state",
    "ui-preferences.json",
    "gateway-connections.json",
    "gateway-connection-tokens.json",
    "kanban/boards/sample/board.json",
}
PATTERNS = (
    *GENERATED,
    CONFIG,
    SOUL,
    ".env",
    RELAY,
    "install_id",
    "platforms/pairing/*.json",
    "plugin-data/hermes-achievements/*.json",
    "plugins/hermes-achievements/*.json",
    "mcp-tokens/*.json",
    "skills/.sync_manifest",
    "skills/.bundled_manifest",
    "skills/fixture/SKILL.md",
    "cron/**/*.jsonl",
    "cron/bot_chat_pending/*.json",
    "cron/suggestions.json",
    "config.yaml.bak.*",
    "backups/config/config.yaml.*",
)


@cache
def _files(seed, release):
    # Same oracle as dump.stage_snapshot's portable branch. Reading members directly also
    # avoids materializing SQLite databases and relying on host path/case or permission rules.
    result = {}
    with tarfile.open(DATA / seed / f"{release}.tar.xz", "r:xz") as archive:
        for member in archive:
            if member.isdir():
                continue
            assert member.isfile()
            path = PurePosixPath(member.name).relative_to("home").as_posix()
            prefix = PROFILE if path.startswith(PROFILE) else ""
            key = path.removeprefix(prefix)
            if not _selected(key):
                continue
            stream = archive.extractfile(member)
            assert stream is not None
            with stream:
                result.setdefault(prefix, {})[key] = Image(stream.read(), member.mode)
    return result


@cache
def _selected(key):
    path = PurePosixPath(key)
    return any(path.full_match(pattern) for pattern in PATTERNS)


def _apply_delta(before, after):
    if not isinstance(before, dict) or not isinstance(after, dict):
        return after
    # Keep unchanged subtrees, rebuild in the target projection's order (including schema columns).
    return {
        key: before[key]
        if key in before and json.dumps(before[key]) == json.dumps(value)
        else _apply_delta(before.get(key), value)
        for key, value in after.items()
    }


def _json_save(target, key, current, previous):
    family = {
        SCHEMA: "schema_columns",
        JOBS: "jobs",
        "auth.json": "auth",
        "skills/.sync_state": "sync_state",
        "gateway_state.json": "gateway",
    }.get(key, "common")
    data: dict = jsonfiles.load(target, current.data, family=family)
    old = previous.mode if previous else None
    if previous:
        data = _apply_delta(jsonfiles.load(target, previous.data, family=family), data)
    if key == SCHEMA:
        return jsonfiles.schema_columns(target, **data, platform=POSIX)
    if key == JOBS:
        return jsonfiles.jobs(target, data["jobs"], data["updated_at"], platform=POSIX)
    if key == PROMPT:
        data.pop("version")
        return jsonfiles.skills_prompt(target, **data, old=old, platform=POSIX)
    if key == "channel_directory.json":
        return jsonfiles.channel_directory(target, **data, old=old, platform=POSIX)
    if key == "auth.json":
        stamp = data.pop("updated_at")
        return jsonfiles.auth(target, data, stamp, platform=POSIX)
    if key == "sessions/sessions.json":
        data.pop("_README")
        return jsonfiles.sessions(target, data, platform=POSIX)
    if key == "gateway_state.json":
        return jsonfiles.gateway_seed(target, data["timestamp"], platform=POSIX)
    if key == "skills/.sync_state":
        return jsonfiles.sync_state(target, data, old=old, platform=POSIX)
    if key == "ui-preferences.json":
        data.pop("version")
        return jsonfiles.preferences(target, **data, platform=POSIX)
    if key.startswith("gateway-connection"):
        return jsonfiles.gateway_connections(
            target, data, tokens=key == "gateway-connection-tokens.json", platform=POSIX
        )
    if key.startswith("platforms/pairing/"):
        return jsonfiles.pairing(target, {}, data, platform=POSIX)
    if key.startswith("kanban/"):
        return jsonfiles.board(target, data, old=old, platform=POSIX)
    raise AssertionError(key)


@cache
def _config_edits(target, prior, current):
    """The rung edits are persisted before the separate version stamp, not just for agent edits."""
    before = config.load(target, prior.data)
    after = config.load(target, current.data)
    candidate = _apply_delta(before, after)
    intermediate = {**candidate, "_config_version": before["_config_version"]}
    events = [prior]
    if intermediate != before and intermediate != candidate:
        events.append(config.save(target, intermediate, prior.data, old=prior.mode, platform=POSIX))
    final = config.save(target, candidate, events[-1].data, old=events[-1].mode, platform=POSIX)
    assert final == current
    assert config.save(target, after, final.data, old=final.mode, platform=POSIX) == final
    return [*events, final]


def _copies(files):
    return {
        name: image for name, image in files.items() if name.startswith(("config.yaml.", "backups/config/"))
    }


def _seed_loads(target, current, good):
    # The driver first settles a minimal config, then places the authored fixture. When settlement
    # edits the latter its original bytes are preserved as the middle snapshot.
    if not since(target, "0.21.3"):
        assert not good
        return []
    assert len(good) in (2, 3)
    initial = config.save(
        target,
        config.load(target, good[0].data),
        b"",
        preserve={("agent", "clarify_timeout")},
        platform=POSIX,
    )
    if len(good) == 3:
        return [initial, *_config_edits(target, good[1], current)]
    return [initial, current]


def _check_config(target, files, previous):
    if CONFIG not in files:
        assert CONFIG not in previous and not _copies(files)
        return
    current = files[CONFIG]
    expected = _copies(files)
    names = sorted(k for k in expected if k.startswith(GOOD))
    assert all(re.fullmatch(re.escape(GOOD) + r"\d{8}-\d{6}", k) for k in names)
    if not previous:
        events = _seed_loads(target, current, [expected[k] for k in names])
        # The loose backup is authored, including its initial mode, not a save of config.yaml.
        source = expected["backups/config/" + LOOSE if events else LOOSE]
        copies = {LOOSE: Image(b"fixture_neighbor: backup\n", source.mode)}
        if events:
            copies = config.sweep_backups(target, copies, platform=POSIX)
    else:
        prior = previous[CONFIG]
        if prior.data == current.data:
            assert current == prior
            events = []
        else:
            events = _config_edits(target, prior, current)
        copies = _copies(previous)
        if since(target, "0.21.3"):
            copies = config.sweep_backups(target, copies, platform=POSIX)
    incoming = [k for k in names if k not in copies]
    # Only the first good-backup release has three distinct loads close enough for a
    # same-second collision. Even then both endpoints and all surviving bytes must match.
    collision = target == "0.21.3" and previous and len(events) == 3 and len(incoming) == 2
    for i, event in enumerate(events):
        good = {k: v for k, v in copies.items() if k.startswith(GOOD)}
        newest = good[max(good)].data if good else None
        occupied = bool(collision and i == 1)
        stamp = incoming[0].removeprefix(GOOD) if incoming else "unexpected"
        sibling = config.backup(
            target, event.data, event.mode, stamp=stamp, newest=newest, occupied=occupied, platform=POSIX
        )
        if sibling:
            name, image = sibling
            assert name == incoming.pop(0)
            for stale in config.stale_backups(target, sibling, good):
                del copies[stale]
            copies[name] = image
    assert copies == expected


def _other_image(target, prefix, key, files, previous):
    image = files[key]
    prior = previous.get(key)
    if key == SOUL:
        if prior is None:
            return text.soul(target, platform=POSIX)
        edit = text.remove_protocol if since(target, "0.21.1") else text.upgrade_soul
        return edit(target, prior.data, old=prior.mode, platform=POSIX)
    if key == "install_id":
        assert re.fullmatch(rb"[a-f0-9]{32}\n", image.data)
        return text.install_id(target, image.data.decode().strip(), platform=POSIX)
    if key.startswith("plugin-data/"):
        source = key.replace("plugin-data/", "plugins/")
        return text.achievement(target, (previous or files)[source].data, platform=POSIX)
    if key == RELAY:
        return relay_toml(target, tomllib.loads(image.data.decode()), platform=POSIX)
    if key == ".env":
        if RELAY in files and RELAY not in previous:
            # The pre-conversion authored fixture is also present on the early seed diagonal.
            source = prior or _files(RELEASES[0], RELEASES[0])[prefix][key]
            path = "/work/home/" + prefix + RELAY
            result = dotenv.relay(target, source.data, path, files[RELAY], old=source.mode, platform=POSIX)
            assert result.siblings == ((RELAY, files[RELAY]),)
            return Image(result.data, result.mode)
        assert prior is not None
        return dotenv.edit(
            target, prior.data, "TERMINAL_VERCEL_RUNTIME", None, old=prior.mode, platform=POSIX
        )
    return _json_save(target, key, image, prior)


CASES = [(line.name, None, line.seed) for line in lineages()] + [pair for r in RELEASES for pair in pairs(r)]


@pytest.mark.parametrize("seed,before,target", CASES)
def test_release_images(seed, before, target):
    homes = _files(seed, target)
    old = _files(seed, before) if before else {}
    assert set(homes) == ({""} if seed.startswith("fresh-") else {"", PROFILE})
    for prefix, files in homes.items():
        previous = old[prefix] if before else {}
        _check_config(target, files, previous)
        assert previous.keys() - _copies(previous).keys() <= files.keys()
        if previous:
            # Independent negative controls: no transition in the corpus rewrites these families.
            for key, image in previous.items():
                if key.startswith(("mcp-tokens/", "platforms/pairing/", "skills/", "plugins/")) or key in {
                    JOBS,
                    "sessions/sessions.json",
                    "gateway_state.json",
                    "ui-preferences.json",
                    "gateway-connections.json",
                    "gateway-connection-tokens.json",
                    RELAY,
                    "channel_directory.json",
                }:
                    assert files[key] == image, key
        for key in files.keys() - _copies(files).keys() - {CONFIG}:
            if key in previous and previous[key].data == files[key].data:
                assert files[key] == previous[key], key
                continue
            if not before and not seed.startswith("fresh-"):
                # Rich inputs, not creations: SDK token examples, sync source, user skill,
                # authored persona and pre-cutover dotenv, legacy achievement sources.
                if (
                    key.startswith(("mcp-tokens/", "plugins/", "skills/fixture/"))
                    or key == "skills/.sync_manifest"
                ):
                    continue
                if key == SOUL:
                    assert files[key].data.startswith(b"# Fixture\n")
                    continue
                if key == ".env" and RELAY not in files:
                    assert b"HERMES_NEMO_RELAY_ATIF_ENABLED=true" in files[key].data
                    continue
            assert _other_image(target, prefix, key, files, previous) == files[key], key


@pytest.mark.parametrize("target", RELEASES)
def test_duplicate_profile(target):
    raw = _files("negative-duplicate", "0.21.5")[PROFILE][CONFIG].data
    settings = config.reader_settings(target)
    if since(target, "0.21.6"):
        with pytest.raises(DuplicateKeyError):
            config.load(target, raw)
        with pytest.raises(yamlio.DuplicateKeyError):
            yamlio.load(raw.decode(), **settings)
    else:
        assert config.load(target, raw)["fixture_neighbor"] == "final"
        assert yamlio.get(yamlio.load(raw.decode(), **settings), ("fixture_neighbor",)) == "final"
