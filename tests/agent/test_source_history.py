"""A repeated task starts from the source that last held up; outages are not verdicts; revoked
sources are neither suggested nor fetched."""

from agent import source_history as sh
from tools.website_policy import check_website_access

DAY = 86400.0
NOW = 1_800_000_000.0
TASK = "Quarterly  sales report"
DATASET = "https://data.example.gov/sales/2026"
MIRROR = "https://mirror.example.net/sales-2024.csv"
FLAKY = "https://slow.example.org/sales"


def test_suggests_verified_dataset_over_corrected_mirror_and_ignores_timeouts(tmp_path):
    # The mirror helped long ago, then was corrected as obsolete; the dataset was verified
    # recently and has since timed out once. A host that only ever timed out stays neutral.
    sh.record(TASK, MIRROR, "verified", now=NOW - 200 * DAY, home=tmp_path)
    sh.record(TASK, MIRROR, "verified", now=NOW - 190 * DAY, home=tmp_path)
    sh.record(TASK, MIRROR, "wrong", "2024 figures, superseded", now=NOW - 40 * DAY, home=tmp_path)
    sh.record(TASK, DATASET + "/", "verified", now=NOW - 7 * DAY, home=tmp_path)
    sh.record(TASK, DATASET, "unavailable", "timeout", now=NOW - 1 * DAY, home=tmp_path)
    for _ in range(3):
        sh.record(TASK, FLAKY, "unavailable", "timeout", now=NOW - 2 * DAY, home=tmp_path)

    best = sh.suggest("quarterly sales report", now=NOW, home=tmp_path)
    verdicts = {s.source: s.verdict for s in sh.standings(TASK, now=NOW, home=tmp_path)}

    assert best is not None and best.source == DATASET
    assert verdicts == {DATASET: "reliable", MIRROR: "avoid", FLAKY: "transient"}
    assert sh.suggest("a different task", now=NOW, home=tmp_path) is None


def test_revoked_source_is_never_suggested_or_fetched(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    sh.record(TASK, DATASET, "verified", now=NOW - DAY)
    sh.record(TASK, MIRROR, "verified", now=NOW - 30 * DAY)
    assert check_website_access(DATASET + "/q3.csv") is None

    sh.revoke(DATASET, "license withdrawn")

    fallback = sh.suggest(TASK, now=NOW)
    assert fallback is not None and fallback.source == MIRROR
    blocked = check_website_access(DATASET + "/q3.csv?fmt=csv")
    assert blocked and blocked["rule"] == DATASET
    assert check_website_access("https://data.example.gov/sales/2026-archive") is None
    assert check_website_access(MIRROR) is None

    assert sh.restore(DATASET)
    assert check_website_access(DATASET) is None
