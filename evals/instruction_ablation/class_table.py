#!/usr/bin/env python3
"""Render the claim-classification table for the always-on instruction files."""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
rows = list(csv.DictReader((OUT / "claims.tsv").open(), delimiter="\t"))

by_doc: dict[str, dict] = {}
for r in rows:
    d = by_doc.setdefault(r["doc"], {"claims": 0, "restates-code-or-types": 0,
                                     "enforceable-candidate": 0, "irreducible-judgment": 0})
    d["claims"] += 1
    d[r["bucket"]] += 1

summary = json.loads((OUT / "summary.json").read_text()) if (OUT / "summary.json").exists() else {}
inv = {r["path"]: r for r in csv.DictReader((OUT / "inventory.tsv").open(), delimiter="\t")}

lines = ["# Claim classification — always-on instruction files", "",
         "Buckets: **restates-code** (delete), **enforceable** (convert to a check, then delete),",
         "**judgment** (keep only if concise). Every row is a claim extracted from a bullet or",
         "sentence; a claim may span a wrapped line.", "",
         "| file | bytes | claims | restates code | enforceable | judgment |",
         "|---|---:|---:|---:|---:|---:|"]
for doc in sorted(by_doc, key=lambda d: -int(inv.get(d, {}).get("bytes", 0) or 0)):
    d = by_doc[doc]
    b = inv.get(doc, {}).get("bytes", "?")
    lines.append(f"| `{doc}` | {b} | {d['claims']} | {d['restates-code-or-types']} | "
                 f"{d['enforceable-candidate']} | {d['irreducible-judgment']} |")
tot = {k: sum(d[k] for d in by_doc.values()) for k in ("claims", "restates-code-or-types",
                                                       "enforceable-candidate", "irreducible-judgment")}
lines.append(f"| **total** | | **{tot['claims']}** | **{tot['restates-code-or-types']}** | "
             f"**{tot['enforceable-candidate']}** | **{tot['irreducible-judgment']}** |")
(OUT / "CLASSIFICATION.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
