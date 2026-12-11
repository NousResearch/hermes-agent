"""Check the routine catalogues: table shape, ids, variant order, and coverage of the per-pair specs.

Run from anywhere: `python3 upgrade-tool/docs/catalogue/check_catalogue.py [--uncited] [--plan TARGET]`.
Exit status 1 when a table problem is found. Uncited spec entries are reported, not failed: many
section-3 entries of the specs written before SPEC-BRIEF.md are recovery or umbrella steps.
"""

import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
RESEARCH = HERE.parent / "research"
RELEASES: list[str] = (
    "0.20.0 0.20.1 0.20.2 0.20.3 0.20.4 0.20.5 0.20.6 0.21.0 0.21.1 0.21.2 0.21.3 0.21.4 0.21.5 0.21.6 "
    "0.21.7 0.22.0 0.22.2 0.22.1 0.22.3 0.22.4 0.22.5 0.22.6 0.22.7 0.23.0 0.23.1 0.23.2 0.23.3 0.23.4 "
    "0.23.5 0.23.6 1.0.0 1.0.1 1.0.2"
).split()
TARGETS = RELEASES[1:]
CATALOGUES = sorted(p for p in HERE.glob("*.md") if p.stem == p.stem.lower())


def section(text: str, number: int) -> str:
    match = re.search(rf"(?ms)^## {number}\..*?(?=^## \d+\.|\Z)", text)
    return match.group(0) if match else ""


def membership(path: Path, problems: list[str]) -> dict[str, list[str]]:
    """Routine id -> 32 cells (variant first release or '') from section 5 of one catalogue."""
    text = path.read_text(encoding="utf-8")
    headings = {h.strip().strip("`").split()[0].strip("`") for h in re.findall(r"(?m)^### +(.+)$", section(text, 3))}
    rows: list[list[str]] = []
    for line in section(text, 5).splitlines():  # the first table of the section only
        if line.startswith("|"):
            rows.append(line[1:-1].split("|"))
        elif rows:
            break
    table: dict[str, list[str]] = {}
    if not rows or [c.strip() for c in rows[0][1:]] != TARGETS:
        problems.append(f"{path.name}: membership header is not the 32 targets in chain order")
        return table
    for row in rows[2:]:
        rid, cells = row[0].strip().strip("`"), [c.strip().strip("`") for c in row[1:]]
        if len(cells) != len(TARGETS):
            problems.append(f"{path.name}: {rid}: {len(cells)} cells")
            continue
        for target, cell in zip(TARGETS, cells, strict=True):
            if cell and cell not in RELEASES:
                problems.append(f"{path.name}: {rid}@{target}: unknown release {cell!r}")
            elif cell and RELEASES.index(cell) > RELEASES.index(target):
                problems.append(f"{path.name}: {rid}@{target}: variant {cell} is later than the target")
        table[rid] = cells
    if headings != set(table):
        problems.append(f"{path.name}: section 3 headings and table rows differ: "
                        f"{sorted(headings ^ set(table))[:8]}")
    return table


def uncited() -> list[str]:
    """Section-3 entries of the specs that no catalogue cites as `<spec file>:L<line>`."""
    cited: dict[str, set[int]] = defaultdict(set)
    text = "\n".join(p.read_text(encoding="utf-8") for p in CATALOGUES)
    for name, blob in re.findall(r"([\w.]+__[\w.]+\.md)`?:((?:L\d+(?:[–-]L?\d+)?(?:, ?|; ?)?)+)", text):
        for first, last in re.findall(r"L(\d+)(?:[–-]L?(\d+))?", blob):
            cited[name].update(range(int(first), int(last or first) + 1))
    missing = []
    for spec in sorted(RESEARCH.glob("[01].*__*.md")):
        current = 0
        for number, line in enumerate(spec.read_text(encoding="utf-8").splitlines(), 1):
            if line.startswith("## "):
                match = re.match(r"## (\d+)\.", line)
                current = int(match.group(1)) if match else 0
            elif current == 3 and line.startswith("### ") and number not in cited[spec.name]:
                missing.append(f"{spec.name}:L{number} {line[4:80]}")
    return missing


def main() -> int:
    problems: list[str] = []
    owners: dict[str, list[str]] = defaultdict(list)
    per_target: Counter[str] = Counter()
    tables = {}
    for path in CATALOGUES:
        tables[path.stem] = table = membership(path, problems)
        print(f"{path.stem:16} {len(table):3} routines")
        for rid, cells in table.items():
            owners[rid].append(path.stem)
            per_target.update(t for t, c in zip(TARGETS, cells, strict=True) if c)
    duplicates = {rid: names for rid, names in owners.items() if len(names) > 1}
    print(f"{len(owners)} unique routine ids; duplicates: {duplicates or 'none'}")
    print("steps per target:", " ".join(f"{t}:{per_target[t]}" for t in TARGETS))
    if "--plan" in sys.argv:
        target = sys.argv[sys.argv.index("--plan") + 1]
        for name, table in tables.items():
            for rid, cells in table.items():
                if cells[TARGETS.index(target)]:
                    print(f"  {name}: {rid} @ {cells[TARGETS.index(target)]}")
    missing = uncited()
    print(f"spec section-3 entries not cited by any catalogue: {len(missing)}")
    if "--uncited" in sys.argv:
        print("\n".join(missing))
    print(f"{len(problems)} table problems" + (":\n" + "\n".join(problems[:40]) if problems else ""))
    return 1 if problems or duplicates else 0


if __name__ == "__main__":
    sys.exit(main())
