"""Intersect DRIVER.md's exercised passes with per-stage DONE evidence."""

import argparse
import json
import re
from pathlib import Path

from archives import DATA


def collect(logs: Path) -> dict:
    report = (DATA.parents[2] / "docs/golden/DRIVER.md").read_text(encoding="utf-8")
    manifest = json.loads((DATA / "manifest.json").read_bytes())
    result = {}
    for section in report.split("\n## ")[1:]:
        target = section.split()[0]
        if target not in manifest["releases"]:
            continue
        eligible = {
            name
            for name, status, scope in re.findall(
                r"^\|([^|\n]+)\|([^|\n]+)\|([^|\n]+)\|", section, re.MULTILINE
            )
            if status == "EXERCISED" or (status == "FAILED" and "completed calls including retries" in scope)
        }
        cases = {}
        for name, stages in manifest["stages"].items():
            if target not in stages or next(iter(stages)) == target:
                continue
            log = (logs / f"{name}__{target}.log").read_text(encoding="utf-8")
            done = set(re.findall(r"^DONE (\S+)", log, re.MULTILINE))
            for item in sorted(eligible & done):
                cases.setdefault(item, []).append(name)
        # Most passes share a cohort. Keep the actual names rather than
        # inferring coverage from a seed kind or a release-wide pass count.
        groups = {}
        for item, names in sorted(cases.items()):
            groups.setdefault(tuple(names), []).append(item)
        result[target] = [{"lineages": names, "passes": items} for names, items in groups.items()]
    if list(result) != manifest["releases"]:
        raise ValueError("incomplete driver evidence")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    result = collect(parser.parse_args().logs)
    (DATA / "passes.json").write_bytes((json.dumps(result, indent=2) + "\n").encode())
    print(
        "Pass/lineage observations:",
        sum(len(g["lineages"]) * len(g["passes"]) for groups in result.values() for g in groups),
    )
