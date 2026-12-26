#!/usr/bin/env python3
"""Gate a reused skills-index snapshot before a docs deploy publishes it.

Mirrors ``publicationIndex()`` in apps/docs/scripts/prepare-catalogs.mjs: a
reused artifact or live index can predate a source retirement, so the shared
minimum from scripts/ci/skills-index-policy.json applies to the rows that
survive the retired-source filter, not to the raw count. A candidate that
falls below the floor after filtering is rejected here so deploy-site.yml
falls through to the next input or a fresh crawl instead of aborting at
publication time (validateFeeds would refuse to ship it).

Exit codes: 0 = snapshot usable; non-zero = try the next input / crawl.
"""

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit

POLICY = json.loads(Path(__file__).with_name("skills-index-policy.json").read_text(encoding="utf-8-sig"))
RETIRED = {source.strip().lower() for source in POLICY["retiredSources"]}
RETIRED_HOSTS = {host.strip().lower() for host in POLICY["retiredHosts"]}
_TRIM_CHARS = "/ \t\r\n"


def _is_retired_source(value):
    return isinstance(value, str) and value.strip().lower() in RETIRED


def _is_retired_identifier(value):
    if not isinstance(value, str):
        return False
    text = value.strip(_TRIM_CHARS)
    if not text:
        return False
    if text.startswith("@"):
        return True
    lowered = text.lower()
    if lowered.startswith(("http://", "https://")):
        try:
            host = (urlsplit(text).hostname or "").removeprefix("www.")
        except ValueError:
            return False
        return host in RETIRED_HOSTS
    return "/" in lowered and lowered.split("/", 1)[0].strip() in RETIRED


def is_retired(row):
    """Match retiredSkill() in apps/docs/scripts/validate-feeds.mjs and source_refusal_notice()."""
    if not isinstance(row, dict):
        return False
    return (
        _is_retired_source(row.get("source"))
        or _is_retired_identifier(row.get("identifier"))
        or _is_retired_identifier(row.get("installIdentifier"))
    )


def validate(path, min_generated_at=""):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        print(f"invalid skills index JSON: {exc}", file=sys.stderr)
        return 1
    skills = data.get("skills") if isinstance(data, dict) else None
    if not isinstance(skills, list):
        print("skills index too small: missing", file=sys.stderr)
        return 1
    skill_count = data.get("skill_count")
    if isinstance(skill_count, bool) or not isinstance(skill_count, int) or skill_count != len(skills):
        print("skills-index.json skill_count disagrees with skills", file=sys.stderr)
        return 1
    retained = [row for row in skills if not is_retired(row)]
    if len(retained) < POLICY["minTotal"]:
        print(
            f"skills index too small after the retired-source filter: "
            f"{len(retained)} of {len(skills)} retained",
            file=sys.stderr,
        )
        return 1
    # prepare-catalogs.mjs rejects an index older than 26 hours; crawl instead of failing there.
    try:
        generated = datetime.fromisoformat(data.get("generated_at"))
        age = datetime.now(UTC) - generated
    except (TypeError, ValueError):
        print("skills index has no valid generated_at", file=sys.stderr)
        return 1
    if age > timedelta(hours=26):
        print(f"skills index is stale: generated {data['generated_at']}", file=sys.stderr)
        return 1
    if min_generated_at and generated < datetime.fromisoformat(min_generated_at) <= datetime.now(UTC):
        print("skills index predates the published mirror", file=sys.stderr)
        return 1
    print(f"skills index ready: {len(retained)} of {len(skills)} skills after the retired-source filter")
    return 0


if __name__ == "__main__":
    sys.exit(validate(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ""))
