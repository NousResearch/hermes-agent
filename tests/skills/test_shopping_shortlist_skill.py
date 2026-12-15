"""Shopping shortlist: opt-in, profile-local records that a later process can reopen.

Every step runs the shipped helper as its own subprocess (a fresh interpreter, like a new chat),
with HERMES_HOME pointed at a temporary profile home.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "optional-skills" / "productivity" / "shopping-shortlist" / "scripts" / "shortlist.py"


def _cli(home: Path, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "HERMES_HOME": str(home)}
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        stdin=subprocess.DEVNULL,
        check=False,
    )


def _add(home: Path, variant: str, seller: str, price: str, observed: str, why: str) -> subprocess.CompletedProcess:
    return _cli(
        home, "add", "--product", "Trail Runner 4", "--variant", variant, "--seller", seller,
        "--price", price, "--shipping", "5", "--tax", "1.50", "--currency", "USD",
        "--observed-at", observed, "--why", why, "--con", "heavier than v3",
        "--url", f"https://{seller.lower().replace(' ', '-')}.example/p/1?session=abc#reviews",
    )


def test_two_sizes_at_two_sellers_survive_restart_stay_separate_and_go_stale(tmp_path):
    home = tmp_path / "profile"
    off = _add(home, "US 10 wide", "Shop A", "120", "2027-03-01T12:00:00Z", "wide toe box")
    assert off.returncode == 3 and not (home / "shopping-shortlist").exists()

    assert _cli(home, "enable").returncode == 0
    assert _add(home, "US 10 wide", "Shop A", "120", "2027-03-01T12:00:00Z", "wide toe box for long runs").returncode == 0
    assert _add(home, "US 10.5 regular", "Shop B", "110", "2027-03-09T12:00:00Z", "cheaper if half size fits").returncode == 0
    assert _add(home, "us 10  WIDE", "shop a", "99", "2027-03-09T12:00:00Z", "dup").returncode == 5
    assert _cli(home, "note", "s2", "sister says it runs small").returncode == 0
    assert _cli(home, "reprice", "s1", "--price", "100", "--currency", "USD").returncode == 2
    for price in ("NaN", "Infinity", "1e99"):
        invalid = _add(home, "invalid", "Shop B", price, "2027-03-02", "bad")
        assert invalid.returncode == 2 and "Traceback" not in invalid.stderr
    assert _cli(home, "reprice", "s1", "--price", "100", "--currency", "USD", "--shipping", "0", "--tax", "0",
                "--observed-at", "2027-03-02T12:00:00Z").returncode == 0

    for day in ("2027-03-11", "2027-02-28"):
        assert _cli(home, "reprice", "s1", "--price", "2", "--currency", "USD", "--shipping", "0", "--tax", "0",
                    "--observed-at", day).returncode == 0
    listing = _cli(home, "list", "--as-of", "2027-03-05")
    assert "100.00 USD" in listing.stdout and "s2" in listing.stdout and "no price observed" in listing.stdout
    items = json.loads(_cli(home, "list", "--as-of", "2027-03-05", "--json").stdout)
    assert items[0]["all_in"] == "100.00" and items[1]["status"] == "no_quote_as_of"
    assert items[1]["observations"] == [] and "110" not in json.dumps(items[1])
    assert _cli(home, "compare", "--all", "--as-of", "2027-03-05").returncode != 0
    later = _cli(home, "compare", "s1", "s2", "--as-of", "2027-03-10T12:00:00Z", "--json")
    assert later.returncode == 0, later.stderr
    report = json.loads(later.stdout)
    s1, s2 = report["items"]
    assert [s1["variant"], s2["variant"]] == ["US 10 wide", "US 10.5 regular"]
    assert s1["rationale"] == "wide toe box for long runs" and s1["price_history"] == 3
    assert [o["price"] for o in s1["observations"]] == ["2.00", "120.00", "100.00"]
    assert s1["all_in"] == "100.00" and s1["stale"] is True
    assert s2["all_in"] == "116.50" and s2["stale"] is False and s2["notes"][0]["text"] == "sister says it runs small"
    assert s1["source_url"] == "https://shop-a.example/p/1"
    assert "Lowest fresh all-in price: s2 (116.50 USD)" in report["summary"]

    draft = _cli(home, "compare", "s1", "s2", "--as-of", "2027-03-10T12:00:00Z").stdout
    assert "STALE" in draft and "No price watch, alert or purchase was started" in draft
    stored = (home / "shopping-shortlist" / "shortlist.json").read_text(encoding="utf-8")
    assert "session=abc" not in stored


def test_html_draft_is_static_and_escaped_and_profiles_do_not_share(tmp_path):
    home, other = tmp_path / "a", tmp_path / "b"
    _cli(home, "enable")
    _add(home, "<script>alert(1)</script>", "Shop A", "10", "2027-03-01T12:00:00Z", "why")
    out = tmp_path / "draft.html"
    assert _cli(home, "compare", "s1", "--all", "--out", str(out)).returncode == 2 and not out.exists()
    assert _cli(home, "compare", "--all", "--as-of", "2027-03-03", "--out", str(out)).returncode == 0
    if os.name != "nt":
        assert out.stat().st_mode & 0o077 == 0
    assert 'href="https://shop-a.example/p/1"' in out.read_text(encoding="utf-8")
    page = out.read_text(encoding="utf-8")
    assert "<script" not in page and "&lt;script&gt;" in page and "http" not in page.split("<body>")[0]
    assert _cli(other, "list").returncode == 3
