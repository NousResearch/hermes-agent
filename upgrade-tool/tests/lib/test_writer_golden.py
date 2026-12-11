"""Unmasked logical saves against both homes at every stage, including the seed diagonal."""

import json
from functools import cache
from pathlib import Path
from stat import S_IMODE
from tempfile import TemporaryDirectory

import pytest
from harness import pairs, stage

from hermes_upgrade import RELEASES
from hermes_upgrade.lib.writers import Image, config, dotenv, jsonfiles, since, text

CONFIG = "config.yaml"
JOBS = "cron/jobs.json"
SCHEMA = "cache/schema_columns.json"
SOUL = "SOUL.md"


def _image(path):
    return Image(path.read_bytes(), S_IMODE(path.stat().st_mode))


@cache
def _files(seed, release):
    # Keep only these file images in memory; no SQLite snapshots or extracted homes persist.
    result = {}
    with TemporaryDirectory() as dest:
        root = stage(seed, release, Path(dest))
        for profile, home in [(False, root), (True, root / "profiles/fixture")]:
            images = {key: _image(home / key) for key in (CONFIG, JOBS, SOUL)}
            if profile:
                images[".env"] = _image(home / ".env")
            if since(release, "0.20.1"):
                images[SCHEMA] = _image(home / SCHEMA)
            backups = [_image(p) for p in sorted((home / "backups/config").glob("config.yaml.good.*"))]
            result[profile] = images, backups
    return result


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
    family = "schema_columns" if key == SCHEMA else "jobs"
    payload = jsonfiles.load(target, current.data, family=family)
    if previous:
        payload = _apply_delta(jsonfiles.load(target, previous.data, family=family), payload)
    if key == SCHEMA:
        return jsonfiles.schema_columns(target, **payload)
    return jsonfiles.jobs(target, payload["jobs"], payload["updated_at"])


def _check_config(target, current, prior, history, expected):
    after = config.load(target, current.data)
    assert config.save(target, after, current.data, old=current.mode) == current
    events = []
    if prior:
        events.append(prior)
        if current != prior:
            before = config.load(target, prior.data)
            candidate = _apply_delta(before, after)
            if before["agent"] != after["agent"]:
                intermediate = {**before, "agent": candidate["agent"]}
                events.append(config.save(target, intermediate, prior.data, old=prior.mode))
            assert config.save(target, candidate, prior.data, old=prior.mode) == current
    events.append(current)
    prefix = "backups/config/config.yaml.good."
    copies = {prefix + str(i): item for i, item in enumerate(history)}
    for i, event in enumerate(events, len(copies)):
        newest = copies[max(copies)].data if copies else None
        sibling = config.backup(target, event.data, event.mode, stamp=str(i), newest=newest)
        if sibling:
            name, image = sibling
            assert name == prefix + str(i)
            for stale in config.stale_backups(target, sibling, copies):
                del copies[stale]
            copies[name] = image
    assert list(copies.values()) == expected


CASES = [case for r in RELEASES for case in [(r, None, r), *pairs(r)]]


@pytest.mark.parametrize("seed,before,target", CASES)
def test_release_images(seed, before, target):
    for profile in (False, True):
        images, backups = _files(seed, target)[profile]
        previous, history = _files(seed, before)[profile] if before else ({}, [])
        _check_config(target, images[CONFIG], previous.get(CONFIG), history, backups)
        for key in (JOBS, SCHEMA):
            if key not in images:
                continue
            assert _json_save(target, key, images[key], None) == images[key]
            if previous and images[key] != previous.get(key):
                assert _json_save(target, key, images[key], previous.get(key)) == images[key]
        # The fixture initially copies a profile persona as ordinary text. Only an actual
        # legacy-stock replacement changes that copy to the secure mode.
        copied = profile and (since(seed, "0.21.0") or not since(target, "0.21.0"))
        assert text.soul(target, secure=not copied) == images[SOUL]
        if previous and previous[SOUL] != images[SOUL]:
            source = previous[SOUL]
            assert text.upgrade_soul(target, source.data, old=source.mode) == images[SOUL]
        if profile:
            assert dotenv.profile(target) == images[".env"]
            if previous:
                assert previous[".env"] == images[".env"]
