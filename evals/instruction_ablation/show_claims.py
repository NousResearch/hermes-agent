#!/usr/bin/env python3
"""Ad-hoc: show enforceable candidates grouped by check family, for adjudication."""
import collections
import csv
import sys
from pathlib import Path

p = Path(__file__).resolve().parent / "out" / "claims.tsv"
rows = list(csv.DictReader(p.open(), delimiter="\t"))
fams = sys.argv[1:] or [
    "doc-path-drift", "hardcoded-hermes-home", "file-size", "branch-ladder",
    "process-identity", "size-cap", "test-shape", "frontmatter", "env-var-for-config",
]
byfam = collections.defaultdict(list)
for r in rows:
    if r["check_family"]:
        byfam[r["check_family"]].append(r)
for fam in fams:
    print(f"### {fam} ({len(byfam[fam])})")
    for r in byfam[fam][:12]:
        print(f"  {r['doc']}:{r['line']}  {r['sentence'][:170]}")
