"""The jupyter-notebook analysis-note helper states what its own run did.

Runs the real CLI in a subprocess on a synthetic CSV and reads back the chart
body and receipt it wrote: counts, denominator and hashes must come from that
execution, and edits to the source must read as stale.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

SCRIPT = (Path(__file__).resolve().parents[2]
          / "optional-skills/data-science/jupyter-notebook/scripts/analysis_note.py")

CSV = (
    "date,region,revenue\n"
    "2026-03-01,North,120.5\n"
    "2026-01-01,South,80\n"
    "2026-02-01,North,\n"      # missing revenue
    "2026-01-01,North,100\n"
    "2026-03-01,South,1;200\n"  # non-numeric revenue
    "2026-02-01,,40\n"         # missing region
)


def _run(tmp_path, *args):
    return subprocess.run([sys.executable, "-I", str(SCRIPT), *args], cwd=tmp_path,
                          capture_output=True, text=True, encoding="utf-8", check=False)


def test_dropped_rows_denominator_and_stale_source(tmp_path):
    data = tmp_path / "sales.csv"
    data.write_text(CSV, encoding="utf-8")
    args = ["sales.csv", "--x", "region", "--y", "revenue", "--agg", "sum",
            "--unit", "revenue=USD", "--receipt", "r.json"]
    first = _run(tmp_path, *args)
    assert first.returncode == 0, first.stderr
    chart = json.loads(first.stdout)
    assert chart["x"] == ["North", "South"]
    assert chart["series"] == [{"name": "revenue", "unit": "USD", "values": [220.5, 80]}]
    assert chart["notes"]["denominator"] == "3 of 6 rows in range plotted"
    assert chart["notes"]["missing"] == ("dropped 3 rows with a missing ('') or non-numeric value "
                                         "(region: 1 missing; revenue: 1 missing, 1 non-numeric)")
    assert chart["provenance"]["sha256"] == hashlib.sha256(data.read_bytes()).hexdigest()
    receipt = json.loads((tmp_path / "r.json").read_text(encoding="utf-8-sig"))
    assert receipt["run"] == chart["provenance"]["run"]
    assert receipt["counts"]["rows_plotted"] == 3

    # Same input and options reproduce the same chart and run id.
    assert _run(tmp_path, *args).stdout == first.stdout
    check = _run(tmp_path, "sales.csv", "--verify", "r.json")
    assert (check.returncode, json.loads(check.stdout)["status"]) == (0, "current")

    data.write_text(CSV.replace("North,100", "North,101"), encoding="utf-8")
    check = _run(tmp_path, "sales.csv", "--verify", "r.json")
    assert (check.returncode, json.loads(check.stdout)["status"]) == (3, "stale")


def test_out_of_order_date_axis_is_refused_until_ordered(tmp_path):
    (tmp_path / "sales.csv").write_text(CSV, encoding="utf-8")
    base = ["sales.csv", "--x", "date", "--y", "revenue", "--agg", "sum", "--type", "line"]
    refused = _run(tmp_path, *base, "--receipt", "a.json")
    assert refused.returncode == 2
    assert "not in date order" in refused.stderr
    assert not (tmp_path / "a.json").exists()
    ordered = _run(tmp_path, *base, "--x-kind", "date", "--receipt", "b.json")
    assert ordered.returncode == 0, ordered.stderr
    assert json.loads(ordered.stdout)["x"] == ["2026-01-01", "2026-02-01", "2026-03-01"]
    bad = _run(tmp_path, "sales.csv", "--x", "region", "--y", "revenue", "--agg", "sum",
               "--type", "line", "--x-kind", "date")
    assert bad.returncode == 2 and "not ISO dates" in bad.stderr
