"""Preview tags due for deletion: listed from Docker Hub, selected by their pull request's close.

Canned HTTP only (Docker Hub listing pages and GitHub pull requests); the clock is injected.
"""
import email.message
import io
import json
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from scripts.ci.docker_preview import cleanup
from scripts.ci.docker_preview.__main__ import main
from scripts.ci.docker_preview.tags import family

NOW = datetime(2026, 12, 8, 5, 29, tzinfo=UTC)
CONTRACT = json.loads(
    (Path(__file__).resolve().parents[2] / "fixtures" / "preview_image_tags.contract.json").read_text(encoding="utf-8"))


def _entry(name, pushed="2026-11-01T00:00:00.000000Z"):
    return {"name": name, "tag_last_pushed": pushed}


def _iso(moment):
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def github(pulls):
    """Canned ``GET /repos/NousResearch/hermes-agent/pulls/{n}``; returns (get, requested numbers)."""
    requested = []

    def get(url):
        assert url.startswith(f"{cleanup.PULLS_URL}/")
        number = int(url.removeprefix(f"{cleanup.PULLS_URL}/"))
        requested.append(number)
        if number not in pulls:
            return 404, {"message": "Not Found", "status": "404"}
        return 200, {"number": number, **pulls[number]}

    return get, requested


def _pull(state, closed=None, merged=False):
    closed_at = None if closed is None else _iso(closed)
    return {"state": state, "closed_at": closed_at, "merged_at": closed_at if merged else None}


def hub(pages):
    """A canned Docker Hub tag listing served page by page; returns (get, requested pages)."""
    requested = []

    def get(url):
        parts = urlsplit(url)
        assert f"{parts.scheme}://{parts.netloc}{parts.path}" == cleanup.HUB_TAGS_URL
        query = parse_qs(parts.query)
        page = int(query["page"][0])
        requested.append((page, query["page_size"][0]))
        following = f"{cleanup.HUB_TAGS_URL}?page_size=100&page={page + 1}" if page < len(pages) else None
        return 200, {"count": sum(map(len, pages)), "next": following, "previous": None, "results": pages[page - 1]}

    return get, requested


def test_lists_every_page():
    pages = [[_entry(f"tag-{page}-{index}") for index in range(100)] for page in range(25)]
    pages.append([_entry("last")])
    get, requested = hub(pages)

    listed = cleanup.hub_tags(get)

    assert [entry["name"] for entry in listed] == [entry["name"] for page in pages for entry in page]
    assert requested == [(page, "100") for page in range(1, 27)]


def test_a_failed_hub_page_fails_the_report():
    served, _ = hub([[_entry("v0.23.3-pr1234-1a2b3c4")], [_entry("latest")]])

    def get(url):
        if parse_qs(urlsplit(url).query)["page"] == ["2"]:
            return 503, {"message": "Service Unavailable"}
        return served(url)

    # A short listing would report fewer tags than are due, so it must not pass as complete.
    with pytest.raises(Exception, match="HTTP 503"):
        cleanup.hub_tags(get)


# PR 1234 has two published commits; PR 7 stays open throughout.
PR_1234 = family("v0.23.3-pr1234-1a2b3c4") + family("v0.24.0-pr1234-e9f8d7c")
PR_7 = family("v0.24.0-pr7-0f0f0f0")
LISTING = [_entry(name) for pair in zip(PR_1234, PR_7 + PR_7) for name in pair]


@pytest.mark.parametrize(
    ("pull", "listed"),
    [
        pytest.param(_pull("closed", NOW - timedelta(days=14)), True, id="unmerged, closed 14 days ago"),
        pytest.param(_pull("closed", NOW - timedelta(days=14), merged=True), True, id="merged, closed 14 days ago"),
        pytest.param(_pull("closed", NOW - timedelta(days=40), merged=True), True, id="merged, closed 40 days ago"),
        pytest.param(_pull("closed", NOW - timedelta(days=14) + timedelta(seconds=1)), False,
                     id="closed 13 days and 23:59:59 ago"),
        pytest.param(_pull("closed", NOW - timedelta(days=13), merged=True), False, id="merged, closed 13 days ago"),
        # Reopening keeps the preview, whatever close date the API still carries.
        pytest.param(_pull("open", NOW - timedelta(days=30)), False, id="reopened after closing 30 days ago"),
    ],
)
def test_lists_the_whole_family_14_days_after_close(pull, listed):
    get, _ = github({1234: pull, 7: _pull("open")})

    due = cleanup.due_tags(LISTING, get, NOW)

    closed = None if pull["closed_at"] is None else datetime.fromisoformat(pull["closed_at"])
    expected = [cleanup.DueTag(tag=name, pr=1234, closed_at=closed, days=(NOW - closed).days) for name in PR_1234]
    assert due == (expected if listed else [])


def test_reads_each_pull_request_once():
    get, requested = github({1234: _pull("closed", NOW - timedelta(days=20)), 7: _pull("open")})

    cleanup.due_tags(LISTING, get, NOW)

    assert sorted(requested) == [7, 1234]


# Names the repository really carries, and near misses a looser matcher would take for a preview.
REAL_SHAPES = [
    "v0.24.0-arm64-desktop",
    "rc.3-v0.24.0-amd64",
    "canary.20261208T064100Z-v0.24.0-arm64-desktop",
    "commit.20261208T064100Z-v0.24.0-desktop",
    "main-amd64",
    "latest-arm64-desktop",
    "v0.23.3-pr1234-1a2b3c4\n",
    "v0.23.3-pr\u0661234-1a2b3c4",
    " v0.23.3-pr1234-1a2b3c4",
    "v0.23.3-pr1234-1a2b3c4-desktop-arm64",
    "",
]
# A listing is JSON: a name that is not a string is skipped like any other foreign name.
NOT_STRINGS = [None, 1234, 12.5, True, ["v0.23.3-pr1234-1a2b3c4"], {"name": "v0.23.3-pr1234-1a2b3c4"},
               b"v0.23.3-pr1234-1a2b3c4"]
DUE_PREVIEW = "v0.23.3-pr42-abcdef1"


@pytest.mark.parametrize("name", CONTRACT["notPreviews"] + REAL_SHAPES + NOT_STRINGS, ids=repr)
def test_never_selects_release_alias_or_foreign_tags(name):
    requested = []

    def every_pr_closed_long_ago(url):
        requested.append(url)
        return 200, _pull("closed", NOW - timedelta(days=400))

    try:
        due = cleanup.due_tags([_entry(name), _entry(DUE_PREVIEW)], every_pr_closed_long_ago, NOW)
    except Exception as error:
        pytest.fail(f"a foreign tag {name!r} must be skipped, not stop the report: {error!r}")

    assert [tag.tag for tag in due] == [DUE_PREVIEW]
    assert requested == [f"{cleanup.PULLS_URL}/42"]


def _select(listing, get):
    """due_tags, where a raised error fails the test: one odd name or number must not stop the report."""
    try:
        return cleanup.due_tags(listing, get, NOW)
    except Exception as error:
        pytest.fail(f"the report stopped: {error!r}")


def test_a_number_that_is_not_a_pull_request_is_listed_14_days_after_its_newest_push():
    listing = [
        _entry("v0.23.3-pr555-1a2b3c4", pushed=_iso(NOW - timedelta(days=30))),
        _entry("v0.23.3-pr555-1a2b3c4-desktop", pushed=_iso(NOW - timedelta(days=13))),
        _entry("v0.23.3-pr556-1a2b3c4", pushed=_iso(NOW - timedelta(days=20))),
        _entry("v0.23.3-pr556-1a2b3c4-desktop", pushed=_iso(NOW - timedelta(days=14))),
    ]
    # Neither number is a pull request (an issue, or no such number): GitHub answers 404.
    get, _ = github({})

    due = _select(listing, get)

    assert due == [
        cleanup.DueTag(tag="v0.23.3-pr556-1a2b3c4", pr=556, closed_at=None, days=14),
        cleanup.DueTag(tag="v0.23.3-pr556-1a2b3c4-desktop", pr=556, closed_at=None, days=14),
    ]


@pytest.mark.parametrize("status", [403, 500])
def test_an_unreadable_pull_request_fails_the_report(status):
    def get(url):
        return status, {"message": "API rate limit exceeded" if status == 403 else "Server Error"}

    # Only a 404 means "not a pull request"; any other answer leaves the close date unknown.
    with pytest.raises(Exception, match=f"HTTP {status}"):
        cleanup.due_tags([_entry("v0.23.3-pr1234-1a2b3c4")], get, NOW)


PR_1234_SLIM = family("v0.23.3-pr1234-1a2b3c4")


@pytest.mark.parametrize("due", [True, False], ids=["due", "none due"])
def test_due_tags_fail_the_job_and_none_due_passes(due):
    closed = NOW - timedelta(days=20 if due else 13)
    get_hub, _ = hub([
        [_entry(name) for name in ("v0.24.0", "latest", *PR_1234_SLIM)],
        [_entry("v0.24.0-pr7-0f0f0f0"), _entry("v0.23.3-pr556-1a2b3c4", pushed=_iso(NOW - timedelta(days=15 if due else 3)))],
    ])
    get_github, _ = github({1234: _pull("closed", closed, merged=True), 7: _pull("open")})

    summary, exit_code = cleanup.report(get_hub, get_github, NOW)

    lines = summary.splitlines()
    if due:
        assert exit_code == 1
        assert "7 preview tags of 2 PR numbers are due for deletion." in lines
        assert [line for line in lines if line.startswith("| `")] == [
            *(f"| `{name}` | #1234 | 2026-11-18 | 20 |" for name in PR_1234_SLIM),
            "| `v0.23.3-pr556-1a2b3c4` | #556 | not a pull request | 15 |",
        ]
    else:
        assert exit_code == 0
        assert "No preview tag is due for deletion." in lines
        assert not [line for line in lines if line.startswith("| `")]


def _message(headers):
    message = email.message.Message()
    for name, value in headers.items():
        message[name] = value
    return message


class _Response(io.BytesIO):
    def __init__(self, body, headers=None):
        super().__init__(json.dumps(body).encode())
        self.status = 200
        self.headers = _message(headers or {})


def test_no_delete_call_is_ever_made(monkeypatch, tmp_path, capsys):
    """The CLI end to end over urllib: every request is a GET, and Docker Hub gets no credential."""
    long_ago = "2020-01-02T03:04:05Z"
    pages = {
        "1": {"next": f"{cleanup.HUB_TAGS_URL}?page_size=100&page=2",
              "results": [_entry(name, long_ago) for name in ("v0.23.3", "latest", *PR_1234_SLIM)]},
        "2": {"next": None, "results": [_entry("v0.24.0-pr7-0f0f0f0"), _entry("v0.23.3-pr556-1a2b3c4", long_ago)]},
    }
    pulls = {"1234": {"state": "closed", "closed_at": long_ago, "merged_at": None}, "7": _pull("open")}
    recorded = []

    def urlopen(request, timeout=None):
        recorded.append(request)
        url = request.full_url
        if url.startswith(f"{cleanup.HUB_TAGS_URL}?"):
            return _Response(pages[parse_qs(urlsplit(url).query)["page"][0]])
        number = url.removeprefix(f"{cleanup.PULLS_URL}/")
        if number in pulls:
            return _Response(pulls[number])
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO(b'{"message": "Not Found"}'))

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setenv("GH_TOKEN", "test-token")
    summary = tmp_path / "summary.md"

    exit_code = main(["cleanup-report", "--summary", str(summary)])

    assert [request.get_method() for request in recorded] == ["GET"] * len(recorded)
    assert all(request.data is None for request in recorded)
    assert sorted(request.full_url for request in recorded) == sorted([
        f"{cleanup.HUB_TAGS_URL}?page_size=100&page=1",
        f"{cleanup.HUB_TAGS_URL}?page_size=100&page=2",
        f"{cleanup.PULLS_URL}/1234",
        f"{cleanup.PULLS_URL}/7",
        f"{cleanup.PULLS_URL}/556",
    ])
    assert [request.get_header("Authorization") for request in recorded if "hub.docker.com" in request.full_url] == [None, None]
    assert {request.get_header("Authorization") for request in recorded if "api.github.com" in request.full_url} == {
        "Bearer test-token"}
    assert exit_code == 1
    written = summary.read_text(encoding="utf-8")
    assert "| `v0.23.3-pr556-1a2b3c4` | #556 | not a pull request |" in written
    assert f"| `{PR_1234_SLIM[0]}` | #1234 | 2020-01-02 |" in written
    assert capsys.readouterr().out.strip() == written.strip()


def test_a_rate_limited_hub_page_is_retried_after_a_wait(monkeypatch, tmp_path):
    """Docker Hub answers one page 429 once: the CLI waits, asks again and reports the whole listing."""
    long_ago = "2020-01-02T03:04:05Z"
    pages = {
        "1": {"next": f"{cleanup.HUB_TAGS_URL}?page_size=100&page=2", "results": [_entry("latest", long_ago)]},
        "2": {"next": None, "results": [_entry("v0.23.3-pr556-1a2b3c4", long_ago)]},
    }
    asked = []

    def urlopen(request, timeout=None):
        url = request.full_url
        asked.append(url)
        page = parse_qs(urlsplit(url).query).get("page", [None])[0]
        if page == "2" and asked.count(url) == 1:
            raise urllib.error.HTTPError(url, 429, "Too Many Requests", {}, io.BytesIO(b"{}"))
        if page:
            return _Response(pages[page])
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO(b'{"message": "Not Found"}'))

    sleeps = []
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(time, "sleep", sleeps.append)
    monkeypatch.setenv("GH_TOKEN", "test-token")
    summary = tmp_path / "summary.md"

    try:
        exit_code = main(["cleanup-report", "--summary", str(summary)])
    except RuntimeError as error:
        pytest.fail(f"one 429 stopped the report: {error!r}")

    assert sleeps == [30]
    assert exit_code == 1
    assert "| `v0.23.3-pr556-1a2b3c4` | #556 | not a pull request |" in summary.read_text(encoding="utf-8")


def _answers(*answers):
    """A canned ``Fetch`` giving ``answers`` in turn, then the last one again; returns (fetch, asked urls)."""
    asked = []

    def fetch(url):
        asked.append(url)
        return answers[min(len(asked), len(answers)) - 1]

    return fetch, asked


def test_a_repeated_429_fails_with_its_status_after_three_retries():
    fetch, asked = _answers((429, None, {}))
    sleeps = []

    with pytest.raises(RuntimeError, match="HTTP 429"):
        cleanup.hub_tags(cleanup.rate_limited(fetch, sleeps.append, lambda: 0.0))

    assert len(asked) == 4
    assert sleeps == [30, 30, 30]


ANSWER = {"number": 1, "state": "open"}


def test_a_429_waits_as_long_as_its_retry_after_asks():
    fetch, _ = _answers((429, None, {"retry-after": "7"}), (200, ANSWER, {}))
    sleeps = []

    answer = cleanup.rate_limited(fetch, sleeps.append, lambda: 0.0)(f"{cleanup.PULLS_URL}/1")

    assert answer == (200, ANSWER)
    assert sleeps == [7]


def test_a_429_without_retry_after_waits_until_its_rate_limit_resets():
    # x-ratelimit-reset is the epoch second the limit resets at (GitHub and Docker Hub).
    fetch, _ = _answers((429, None, {"x-ratelimit-reset": "1012"}), (200, ANSWER, {}))
    sleeps = []

    answer = cleanup.rate_limited(fetch, sleeps.append, lambda: 1000.0)(f"{cleanup.PULLS_URL}/1")

    assert answer == (200, ANSWER)
    assert sleeps == [12]


@pytest.mark.parametrize("headers", [{"retry-after": "3600"}, {"x-ratelimit-reset": "4600"}], ids=["retry-after", "reset"])
def test_a_rate_limit_wait_is_capped_at_a_minute(headers):
    # A wait the 15-minute job cannot afford fails red with the status after the retries instead.
    fetch, _ = _answers((429, None, headers), (200, ANSWER, {}))
    sleeps = []

    cleanup.rate_limited(fetch, sleeps.append, lambda: 1000.0)(f"{cleanup.PULLS_URL}/1")

    assert sleeps == [60]


def test_a_rate_limit_that_already_reset_is_asked_again_at_once():
    # The reset time passed while the answer was on its way (or the clocks differ): no negative sleep.
    fetch, _ = _answers((429, None, {"x-ratelimit-reset": "990"}), (200, ANSWER, {}))
    sleeps = []

    answer = cleanup.rate_limited(fetch, sleeps.append, lambda: 1000.0)(f"{cleanup.PULLS_URL}/1")

    assert answer == (200, ANSWER)
    assert sleeps == [0]


def test_a_github_rate_limit_403_is_retried_after_its_reset():
    # GitHub answers an exhausted primary rate limit with 403 and x-ratelimit-remaining 0.
    limited = {"x-ratelimit-remaining": "0", "x-ratelimit-reset": "1012"}
    fetch, _ = _answers((403, None, limited), (200, ANSWER, {}))
    sleeps = []

    answer = cleanup.rate_limited(fetch, sleeps.append, lambda: 1000.0)(f"{cleanup.PULLS_URL}/1")

    assert answer == (200, ANSWER)
    assert sleeps == [12]


@pytest.mark.parametrize("headers", [{}, {"x-ratelimit-remaining": "4999", "x-ratelimit-reset": "1012"}],
                         ids=["no rate-limit header", "requests remaining"])
def test_a_plain_403_fails_the_report_at_once(headers):
    fetch, asked = _answers((403, None, headers))
    sleeps = []

    with pytest.raises(RuntimeError, match="HTTP 403"):
        cleanup.due_tags([_entry("v0.23.3-pr1234-1a2b3c4")], cleanup.rate_limited(fetch, sleeps.append, lambda: 1000.0), NOW)

    assert len(asked) == 1
    assert sleeps == []


def test_a_github_secondary_rate_limit_403_is_retried_after_its_retry_after():
    # GitHub's secondary rate limit answers 403 with Retry-After while requests still remain.
    fetch, _ = _answers((403, None, {"retry-after": "5", "x-ratelimit-remaining": "4999"}), (200, ANSWER, {}))
    sleeps = []

    answer = cleanup.rate_limited(fetch, sleeps.append, lambda: 1000.0)(f"{cleanup.PULLS_URL}/1")

    assert answer == (200, ANSWER)
    assert sleeps == [5]


@pytest.mark.parametrize("ok", [True, False], ids=["200", "429"])
def test_http_get_returns_the_answer_headers_with_lower_case_names(monkeypatch, ok):
    def urlopen(request, timeout=None):
        if ok:
            return _Response({"next": None, "results": []}, {"X-RateLimit-Remaining": "99"})
        raise urllib.error.HTTPError(request.full_url, 429, "Too Many Requests", _message({"Retry-After": "7"}),
                                     io.BytesIO(b"{}"))

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)

    _, _, headers = cleanup.http_get({})(f"{cleanup.HUB_TAGS_URL}?page_size=100&page=1")

    assert dict(headers) == ({"x-ratelimit-remaining": "99"} if ok else {"retry-after": "7"})


def test_a_listing_entry_without_a_name_is_skipped():
    get, requested = github({42: _pull("closed", NOW - timedelta(days=40))})

    due = _select([{"tag_last_pushed": "2026-01-01T00:00:00Z"}, _entry(DUE_PREVIEW)], get)

    assert [tag.tag for tag in due] == [DUE_PREVIEW]
    assert requested == [42]


@pytest.mark.parametrize("entry", [DUE_PREVIEW, None, 42, [DUE_PREVIEW]], ids=repr)
def test_a_listing_entry_that_is_not_an_object_is_skipped(entry):
    get, requested = github({42: _pull("closed", NOW - timedelta(days=40))})

    due = _select([entry, _entry(DUE_PREVIEW)], get)

    assert [tag.tag for tag in due] == [DUE_PREVIEW]
    assert requested == [42]


def test_a_number_that_is_not_a_pull_request_ages_from_the_newest_push_time_it_has():
    # Docker Hub can answer a null push time; the family's other tags still date it.
    listing = [
        _entry("v0.23.3-pr555-1a2b3c4", pushed=_iso(NOW - timedelta(days=20))),
        _entry("v0.23.3-pr555-1a2b3c4-desktop", pushed=None),
    ]
    get, _ = github({})

    due = _select(listing, get)

    assert due == [cleanup.DueTag(tag=entry["name"], pr=555, closed_at=None, days=20) for entry in listing]


def test_a_not_a_pull_request_tag_without_a_push_time_field_is_dated_by_the_others():
    listing = [
        _entry("v0.23.3-pr555-1a2b3c4", pushed=_iso(NOW - timedelta(days=20))),
        {"name": "v0.23.3-pr555-1a2b3c4-desktop"},
    ]
    get, _ = github({})

    due = _select(listing, get)

    assert due == [cleanup.DueTag(tag=entry["name"], pr=555, closed_at=None, days=20) for entry in listing]


def test_a_number_that_is_not_a_pull_request_and_has_no_push_time_is_kept():
    # Nothing dates it, so it is never listed; the rest of the report goes on.
    listing = [
        _entry("v0.23.3-pr555-1a2b3c4", pushed=None),
        {"name": "v0.23.3-pr555-1a2b3c4-desktop"},
        _entry(DUE_PREVIEW),
    ]
    get, _ = github({42: _pull("closed", NOW - timedelta(days=40))})

    due = _select(listing, get)

    assert [tag.tag for tag in due] == [DUE_PREVIEW]


def test_an_empty_page_ends_the_listing():
    # An empty page that still names a next page must not keep the job paging until its timeout.
    asked = []

    def get(url):
        page = int(parse_qs(urlsplit(url).query)["page"][0])
        asked.append(page)
        following = f"{cleanup.HUB_TAGS_URL}?page_size=100&page={page + 1}" if page < 5 else None
        return 200, {"next": following, "results": [_entry("latest")] if page == 1 else []}

    listed = cleanup.hub_tags(get)

    assert [entry["name"] for entry in listed] == ["latest"]
    assert asked == [1, 2]


def test_retry_after_wins_over_the_rate_limit_reset():
    # GitHub documents Retry-After first when both are sent.
    fetch, _ = _answers((429, None, {"retry-after": "5", "x-ratelimit-reset": "1040"}), (200, ANSWER, {}))
    sleeps = []

    cleanup.rate_limited(fetch, sleeps.append, lambda: 1000.0)(f"{cleanup.PULLS_URL}/1")

    assert sleeps == [5]


def test_a_rate_limited_pull_request_read_is_retried_after_its_reset(monkeypatch, tmp_path):
    """The CLI end to end: GitHub's rate-limit 403 on a pull request read waits until the reset by the clock."""
    long_ago = "2020-01-02T03:04:05Z"
    page = {"next": None, "results": [_entry("v0.23.3-pr1234-1a2b3c4", long_ago)]}
    pull = {"state": "closed", "closed_at": long_ago, "merged_at": None}
    asked = []

    def urlopen(request, timeout=None):
        url = request.full_url
        asked.append(url)
        if url.startswith(f"{cleanup.HUB_TAGS_URL}?"):
            return _Response(page)
        if asked.count(url) == 1:
            limited = _message({"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1012"})
            raise urllib.error.HTTPError(url, 403, "Forbidden", limited, io.BytesIO(b"{}"))
        return _Response(pull)

    sleeps = []
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(time, "sleep", sleeps.append)
    monkeypatch.setattr(time, "time", lambda: 1000.0)
    monkeypatch.setenv("GH_TOKEN", "test-token")
    summary = tmp_path / "summary.md"

    exit_code = main(["cleanup-report", "--summary", str(summary)])

    assert sleeps == [12]
    assert exit_code == 1
    assert "| `v0.23.3-pr1234-1a2b3c4` | #1234 | 2020-01-02 |" in summary.read_text(encoding="utf-8")
