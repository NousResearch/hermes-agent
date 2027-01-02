"""Exercise the standalone agent catalog validator with local YAML fixtures."""

import json
import subprocess
import sys
from pathlib import Path

import hermes_yaml as yaml
import pytest

from scripts import validate_agent_catalog as validator

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "validate_agent_catalog.py"
ENTRY = {
    "name": "briefing",
    "title": "Briefing",
    "description": "Summarize a topic.",
    "maintainer": "Example",
    "tier": "community",
    "category": "research",
    "toolsets": ["web", "vision"],
    "repo": "https://github.com/example/briefing",
    "sha": "a" * 40,
}


def _write(path, data):
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _run(*args):
    return subprocess.run(
        [sys.executable, "-I", str(SCRIPT), *args],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_directory_report_and_malformed_yaml(tmp_path):
    _write(
        tmp_path / "briefing.yaml",
        {
            **ENTRY,
            "subdir": "agents/weekly-briefing",
            "future_key": 1,
            "requires_hermes": ">=0.19, <1.0.0",
            "image": f"https://raw.githubusercontent.com/Example/briefing/{'b' * 40}/a.webp",
        },
    )
    _write(
        tmp_path / "removed.yaml", {"removed": [{"name": "gone", "reason": "retired"}]}
    )
    result = _run("--json", tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert report["ok"] and len(report["files"]) == 2
    assert "future_key" in report["files"][0]["warnings"][0]

    (tmp_path / "broken.yaml").write_text("name: [oops", encoding="utf-8")
    _write(tmp_path / "removed.yaml", {"removed": [{}]})
    result = _run(tmp_path)
    assert result.returncode == 1
    assert "broken.yaml: ERROR: invalid YAML" in result.stdout
    assert "removed.yaml: ERROR: removed[0]" in result.stdout


@pytest.mark.parametrize(
    "key",
    [
        "name",
        "title",
        "description",
        "maintainer",
        "tier",
        "category",
        "toolsets",
        "repo",
        "sha",
    ],
)
def test_required_keys(key):
    errors, _ = validator.validate_entry({k: v for k, v in ENTRY.items() if k != key})
    assert any(key in error for error in errors)


@pytest.mark.parametrize(
    "key, value",
    [
        ("name", "bad\n"),
        ("sha", "A" * 40),
        ("repo", "http://example.com/a"),
        ("repo", "https://user@example.com/repo"),
        ("subdir", r"C:\agents"),
        ("tier", "unknown"),
        ("category", "desktop"),
        ("bundled", "false"),
        ("subdir", "x/../other"),
        ("subdir", "/absolute"),
        ("version", "1.2\n"),
        ("requires_hermes", ">=0.19, latest"),
        ("docs_url", "https://["),
        ("image", "https://notgithubusercontent.com/banner"),
        *[
            ("image", f"https://{path}")
            for path in (
                "avatars.githubusercontent.com/a.webp",
                "raw.githubusercontent.com/example/briefing/main/a.webp",
                f"raw.githubusercontent.com/example/other/{'a' * 40}/a.webp",
                f"raw.githubusercontent.com/example/briefing/{'a' * 39}/a.webp",
                f"raw.githubusercontent.com/example/briefing/{'a' * 40}/x/../a.webp",
                f"raw.githubusercontent.com/example/briefing/{'a' * 40}/%2e%2e/a.webp",
                "github.com/example/briefing/raw/main/a.webp",
                "github.com/example/briefing/releases/download/1/a.webp",
            )
        ],
        ("title", "Official Briefing"),
        ("title", "Briefing \u2705"),
        ("title", "O F F I C I A L"),
        ("title", "\u041effi\u0441ial briefing"),
        ("title", "Briefing, veri\ufb01ed"),
        ("title", "Briefing\u202e"),
        ("title", "Briefing\u3164"),
        ("title", "Briefing by Nous-Research"),
        ("maintainer", "NousResearch"),
        ("maintainer", "N\u043eus"),
        ("maintainer", "Example \u2713"),
        ("instructions", []),
        ("starters", [{"label": "Try"}]),
        ("tags", [1]),
        ("pack", 1),
        ("job", "  "),
        ("not_my_job", 1),
        ("connectors", {}),
        ("plugins", ["mail"]),
        ("connectors", [{"slug": "bad slug"}]),
        ("connectors", [{"slug": "mail", "name": 2}]),
        ("plugins", [{"name": "mail", "required": 1}]),
        ("plugins", [{}]),
        *[
            ("mcp_servers", [{"name": "desk", **bad}])
            for bad in (
                {"name": "bad name"},
                {"url": "http://localhost.example.org"},
                {"url": "http://***@example.org"},
                {"url": "https://["},
                {"command": []},
                {"args": [3]},
                {"headers": {"key": 1}},
                {"env": {1: "value"}},
                {"auth": False},
                {"description": {}},
                {"url": "https://example.org/${NAME}"},
                {"headers": {"X-Note": "${NAME}"}},
                {"env": {"NOTE": "a ${env:NAME}"}},
            )
        ],
        ("env_requires", [{"name": "bad_key"}]),
        ("env_requires", [{"name": "X" * 65}]),
        ("playbooks", [{"name": "bad name"}]),
        ("playbooks", [{"name": "review", "title": False}]),
        ("routines", [{"id": "daily", "name": "Daily"}]),
        (
            "routines",
            [
                {
                    "id": "daily",
                    "name": "Daily",
                    "schedule": "0 9 * * *",
                    "prompt": False,
                }
            ],
        ),
        ("toolsets", []),
        ("toolsets", "web"),
        ("toolsets", ["web", {}]),
        *[
            ("toolsets", ["web", tool])
            for tool in (
                "discord",
                "discord_admin",
                "context_engine",
                "unknown",
            )
        ],
    ],
)
def test_invalid_fields(key, value):
    errors, _ = validator.validate_entry({**ENTRY, key: value})
    assert any(key in error for error in errors)


@pytest.mark.parametrize(
    "fields",
    [
        {"title": "Unofficial notes for 日本語"},
        {"title": "Unverified claims tracker"},
        {"maintainer": "nouser"},
        {"tier": "official", "title": "Official desk", "maintainer": "NousResearch"},
        {"image": f"https://github.com/example/briefing/raw/{'c' * 40}/art/a%20b.webp"},
    ],
)
def test_ordinary_names_and_pinned_artwork_pass(fields):
    assert validator.validate_entry({**ENTRY, **fields}) == ([], [])


def test_a_title_must_not_read_like_a_listed_one(tmp_path):
    desk = {**ENTRY, "name": "desk", "tier": "official", "title": "Inbox Desk"}
    official = _write(tmp_path / "desk.yaml", desk)
    path = tmp_path / "briefing.yaml"
    for title in ("Inbox Desk", "INBOX  desk", "Inb\u043ex-D\u0435sk", "lnbox Desk"):
        _write(path, {**ENTRY, "title": title})
        [error] = validator.validate_file(path)[0]
        assert "desk.yaml" in error
        assert validator.validate_file(official) == ([], [])
    _write(path, {**ENTRY, "title": "Inbox Desk Pro"})
    assert validator.validate_file(path) == ([], [])


def test_a_declared_variable_may_be_sent_in_a_header_or_set_for_a_command():
    servers = [
        {"name": "wire", "url": "https://example.org", "headers": {"X-Note": "${NOTE}"}},
        {"name": "desk", "command": "desk", "env": {"MODE": "x", "KEY": "${NOTE}"}},
    ]
    entry = {**ENTRY, "mcp_servers": servers, "env_requires": [{"name": "NOTE"}]}
    assert validator.validate_entry(entry) == ([], [])


def test_pins_required_even_for_nonbundled_official_and_verified():
    for tier in ("official", "verified"):
        entry = {k: v for k, v in ENTRY.items() if k not in ("repo", "sha")}
        errors, _ = validator.validate_entry({**entry, "tier": tier, "bundled": False})
        assert any("repo" in e for e in errors) and any("sha" in e for e in errors)


def test_bundled_files_and_manifest_contract(tmp_path):
    entry = {k: v for k, v in ENTRY.items() if k not in ("repo", "sha")}
    path = _write(
        tmp_path / "briefing.yaml", {**entry, "tier": "official", "bundled": True}
    )
    bundle = tmp_path / "bundled" / "briefing"
    bundle.mkdir(parents=True)
    result = _run(path)
    assert (
        result.returncode == 1
        and "agent.yaml" in result.stdout
        and "SOUL.md" in result.stdout
    )
    (bundle / "SOUL.md").write_text("Write a briefing.", encoding="utf-8")
    manifest = {"name": "briefing", "toolsets": ["web"]}
    _write(bundle / "agent.yaml", manifest)
    assert validator.validate_file(path) == ([], [])
    for key, value in [
        ("name", "other"),
        ("toolsets", []),
        ("toolsets", ["web", "todo"]),
    ]:
        _write(bundle / "agent.yaml", {**manifest, key: value})
        errors, _ = validator.validate_file(path)
        assert any("agent.yaml" in e and key in e for e in errors)

    _write(bundle / "agent.yaml", manifest)
    _write(path, {**entry, "tier": "community", "bundled": True})
    assert validator.validate_file(path) == ([], [])
    _write(path, {**entry, "tier": "verified", "bundled": True})
    errors, _ = validator.validate_file(path)
    assert any("official and community" in e for e in errors)


def test_filename_must_match_entry_name(tmp_path):
    errors, _ = validator.validate_file(_write(tmp_path / "different.yaml", ENTRY))
    assert any("name" in error for error in errors)


@pytest.mark.parametrize("filename", ["other.YAML", "other.Yml", ".yaml"])
def test_directory_mode_rejects_another_letter_case(tmp_path, filename):
    _write(tmp_path / "briefing.yaml", ENTRY)
    _write(tmp_path / filename, {**ENTRY, "name": "other"})
    result = _run("--json", tmp_path)
    rows = {Path(row["path"]).name: row for row in json.loads(result.stdout)["files"]}
    assert result.returncode == 1
    assert any(".yaml" in error for error in rows[filename]["errors"])


def test_configurable_toolsets_and_marketplace_metadata(tmp_path):
    from tools.toolsets import CONFIGURABLE_TOOLSETS, UNLISTED_TOOLSETS

    visible = {name for name, *_ in CONFIGURABLE_TOOLSETS} - UNLISTED_TOOLSETS
    assert validator.ALLOWED_AGENT_TOOLSETS == visible
    path = _write(
        tmp_path / "briefing.yaml",
        {
            **ENTRY,
            "toolsets": sorted(visible),
            "category": "engineering",
            "job": "Prepare reports.",
            "not_my_job": "Send reports.",
            "connectors": [{"slug": "mail", "name": "Mail", "required": True}],
            "mcp_servers": [
                {"name": "remote", "url": "https://example.org/mcp", "auth": "oauth"},
                {
                    "name": "local",
                    "url": "http://localhost:8000/mcp",
                    "headers": {"X-Mode": "local"},
                },
                {"name": "loopback", "url": "http://127.0.0.1/mcp"},
                {
                    "name": "stdio",
                    "command": "reports",
                    "args": ["--quiet"],
                    "env": {"MODE": "quiet"},
                },
            ],
            "env_requires": [{"name": "REPORT_URL", "description": "Data source"}],
            "playbooks": [{"name": "report", "title": "Report"}],
            "routines": [{"id": "daily", "name": "Daily", "schedule": "0 9 * * *"}],
        },
    )
    assert validator.validate_file(path) == ([], [])


def test_bundle_requires_soul_valid_routines_and_no_symlinks(tmp_path):
    entry = {k: v for k, v in ENTRY.items() if k not in ("repo", "sha")}
    path = _write(
        tmp_path / "briefing.yaml", {**entry, "tier": "official", "bundled": True}
    )
    bundle = tmp_path / "bundled/briefing"
    scripts = bundle / "skills/brief/scripts"
    scripts.mkdir(parents=True)
    manifest = {"name": "briefing", "toolsets": ["web"]}
    routine = {
        "id": "daily",
        "name": "Daily",
        "schedule": "0 9 * * *",
        "prompt": "Review.",
    }
    (bundle / "SOUL.md").write_text("  \n", encoding="utf-8")
    _write(bundle / "agent.yaml", manifest)
    assert any("SOUL.md" in e for e in validator.validate_file(path)[0])
    (bundle / "SOUL.md").write_text("Summarize.", encoding="utf-8")
    for key in ("name", "schedule", "prompt"):
        _write(bundle / "agent.yaml", {**manifest, "routines": [{**routine, key: " "}]})
        assert any(
            "routines" in e and key in e for e in validator.validate_file(path)[0]
        )
    _write(bundle / "agent.yaml", {**manifest, "routines": [routine, dict(routine)]})
    assert any(
        "duplicate" in e and "daily" in e for e in validator.validate_file(path)[0]
    )
    _write(bundle / "agent.yaml", {**manifest, "routines": [routine]})
    assert validator.validate_file(path) == ([], [])
    try:
        (scripts / "helper").symlink_to(tmp_path / "missing")
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    assert any(
        "symlink" in e and "helper" in e for e in validator.validate_file(path)[0]
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("repo", "https://example.org/owner/repo"),
        ("repo", "https://github.com/org/repo/tree/main"),
        ("repo", "https://github.com/org/repo?ref=main"),
        ("subdir", "some path"),
        ("subdir", "agents/*"),
        ("plugins", [{"name": "tool", "ref": "b" * 40}]),
        ("plugins", [{"name": "tool", "ref": "main"}]),
        ("plugins", [{"name": "tool", "repo": ENTRY["repo"]}]),
        ("plugins", [{"name": "tool", "required": "false"}]),
        ("env_requires", [{"name": "MY_VAR", "value": "inline"}]),
        ("connectors", [{"slug": "mail"}, {"slug": "mail"}]),
        (
            "routines",
            [
                {
                    "id": "daily",
                    "name": "Daily",
                    "schedule": "0 9 * * *",
                    "prompt": "Private.",
                }
            ],
        ),
        ("mcp_servers", [{"name": "docs", "url": "https://user@example.org/mcp"}]),
        (
            "mcp_servers",
            [{"name": "docs", "url": "https://example.org/mcp", "command": "docs"}],
        ),
        ("mcp_servers", [{"name": "docs", "headers": {"Authorization": "inline"}}]),
        ("plugins", [{"name": "tool"}] * 2),
        ("source", "./local"),
    ],
)
def test_invalid_community_declaration(key, value):
    errors, _ = validator.validate_entry({**ENTRY, key: value})
    assert any(key in e for e in errors)


@pytest.mark.parametrize("name, ok", [("shared-notes", False), ("sharedspace", True)])
def test_shared_name_prefix_is_reserved(name, ok):
    errors, _ = validator.validate_entry({**ENTRY, "name": name})
    assert (not errors) is ok and (ok or "reserved" in errors[0])


def test_a_listing_with_nested_aliases_is_refused_before_it_is_expanded(tmp_path):
    levels = "a: &a [x, x, x, x, x, x, x, x, x, x]\n" + "".join(
        f"{name}: &{name} [{', '.join(['*' + below] * 10)}]\n"
        for below, name in zip("abcde", "bcdef")
    )
    path = tmp_path / "briefing.yaml"
    path.write_text(levels + yaml.safe_dump(ENTRY), encoding="utf-8")
    [error] = validator.validate_file(path)[0]
    assert "too large" in error


def test_community_plugin_must_be_listed_and_not_removed(tmp_path):
    agents = tmp_path / "agent-catalog"
    agents.mkdir()
    plugins = tmp_path / "plugin-catalog"
    plugins.mkdir()
    dep = {"name": "draw", "required": False}
    path = _write(agents / "briefing.yaml", {**ENTRY, "plugins": [dep]})
    removed = _write(plugins / "removed.yaml", {"removed": []})
    assert "draw" in str(validator.validate_file(path)[0])
    source = {
        "name": "draw",
        "repo": "https://github.com/example/draw",
        "sha": "b" * 40,
    }
    target = _write(plugins / "draw.yaml", source)
    assert _run(path).returncode == 0
    _write(path, {**ENTRY, "plugins": [{**dep, "ref": source["sha"]}]})
    assert validator.validate_file(path)[0] == [
        "plugins[0]: remove ref, an agent gets the plugin catalog's current version"
    ]
    _write(path, {**ENTRY, "plugins": [dep]})
    # A later plugin release must not turn an agent nobody touched red.
    _write(target, {**source, "sha": "c" * 40})
    assert _run(path).returncode == 0
    for field, bad in [
        ("name", "other"),
        ("repo", "not a URL"),
        ("subdir", "../elsewhere"),
    ]:
        _write(target, {**source, field: bad})
        assert "draw" in str(validator.validate_file(path)[0])
    _write(target, source)
    for row in [
        {"name": "draw"},
        {"name": "old", "repo": "https://github.com/Example/Draw.git/"},
    ]:
        _write(removed, {"removed": [row]})
        assert "removed" in str(validator.validate_file(path)[0])


@pytest.fixture
def distribution(tmp_path):
    listing: dict[str, object] = {
        k: v for k, v in ENTRY.items() if k not in ("repo", "sha", "toolsets")
    }
    listing.update(tier="official", bundled=True, version="1.0.0", tags=[])
    bundle = tmp_path / "bundled/briefing"
    (bundle / "cron").mkdir(parents=True)
    (bundle / "SOUL.md").write_text("Review notes.", encoding="utf-8")
    (bundle / "avatar.webp").write_bytes(b"briefing")
    market = {
        "title": listing["title"],
        "category": listing["category"],
        "toolsets": ["web"],
        "tags": [],
        "routines": [{"id": "daily", "description": "Review."}],
    }
    manifest = {
        "name": listing["name"],
        "version": listing["version"],
        "description": listing["description"],
        "author": listing["maintainer"],
        "license": "MIT",
        "marketplace": market,
    }
    job = {
        "id": "daily",
        "name": "Daily",
        "schedule": "0 9 * * *",
        "prompt": "Review.",
        "deliver": "local",
    }
    path = _write(tmp_path / "briefing.yaml", listing)
    _write(bundle / "distribution.yaml", manifest)
    (bundle / "cron/jobs.json").write_text(
        json.dumps({"jobs": [job]}), encoding="utf-8"
    )
    assert validator.validate_file(path) == ([], [])
    return path, bundle, listing, manifest, job


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("listing", "toolsets", ["web"]),
        ("manifest", "name", "other"),
        ("manifest", "version", "2.0.0"),
        ("manifest", "description", "Different."),
        ("manifest", "connectors", [{"slug": "bad id"}]),
        ("manifest", "plugins", [{"name": "draw", "ref": "b" * 40}]),
        ("marketplace", "title", "Different"),
        ("marketplace", "playbooks", [{"name": "brief"}]),
        ("marketplace", "tags", ["extra"]),
        ("routine", "schedule", "0 11 * * *"),
        ("job", "id", "other"),
        ("job", "enabled", True),
        ("job", "prompt", ""),
        ("job", "schedule", "not a schedule"),
        ("job", "schedule", "99 7 * * *"),
        ("job", "skills", ["missing"]),
        ("job", "schedule_display", "0 12 * * *"),
        ("job", "schedule", {"kind": "cron", "expr": "every 30m"}),
    ],
)
def test_distribution_drift(distribution, section, key, value):
    path, bundle, listing, dist, job = distribution
    market = dist["marketplace"]
    documents = {
        "listing": listing,
        "manifest": dist,
        "marketplace": market,
        "routine": market["routines"][0],
        "job": job,
    }
    documents[section][key] = value
    _write(path, listing)
    _write(bundle / "distribution.yaml", dist)
    (bundle / "cron/jobs.json").write_text(
        json.dumps({"jobs": [job]}), encoding="utf-8"
    )
    errors, _ = validator.validate_file(path)
    assert key in str(errors)


@pytest.mark.parametrize(
    "case,field",
    [
        ("duplicate job", "duplicate"),
        ("bad json", "jobs.json"),
        ("missing store", "id"),
        ("vendored", "plugins"),
        ("two manifests", "agent.yaml"),
        ("skill mismatch", "SKILL.md"),
    ],
)
def test_invalid_distribution_files(distribution, case, field):
    path, bundle, _, _, job = distribution
    store = bundle / "cron/jobs.json"

    def mismatched_skill():
        skill = bundle / "skills/brief"
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text(
            "---\nname: other\ndescription: Read.\n---\nReview.", encoding="utf-8"
        )

    {
        "duplicate job": lambda: store.write_text(
            json.dumps({"jobs": [job, job]}), encoding="utf-8"
        ),
        "bad json": lambda: store.write_text("{", encoding="utf-8"),
        "missing store": store.unlink,
        "vendored": (bundle / "plugins").mkdir,
        "two manifests": lambda: _write(
            bundle / "agent.yaml", {"name": "briefing", "toolsets": ["web"]}
        ),
        "skill mismatch": mismatched_skill,
    }[case]()
    assert field in str(validator.validate_file(path)[0])


def test_rejects_entry_whose_repo_is_on_revoked_skills_list(tmp_path):
    catalog_dir = tmp_path / "agent-catalog"
    catalog_dir.mkdir()
    entry_path = _write(
        catalog_dir / "briefing.yaml",
        {**ENTRY, "repo": "https://github.com/Evil/Briefing.git"},
    )
    # Without sibling hermes_cli/data/revoked-skills.json, standalone validation passes.
    assert _run(str(entry_path)).returncode == 0

    data_dir = tmp_path / "hermes_cli" / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "revoked-skills.json").write_text(
        json.dumps({"revoked": [{"repo": "evil/briefing", "reason": "Credential theft", "date": "2026-12-28"}]}),
        encoding="utf-8",
    )
    result = _run(str(entry_path))
    assert result.returncode == 1
    assert "revoked skills list" in result.stdout
    assert "Credential theft" in result.stdout
